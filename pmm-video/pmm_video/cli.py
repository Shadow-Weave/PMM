"""Command-line entry points for PMM."""

import argparse
import json
import sqlite3
import sys
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from .config import PMMError
from .usage import Budget


def _stderr(message):
    print(message, file=sys.stderr, flush=True)


def _json(value):
    print(json.dumps(value, ensure_ascii=False, allow_nan=False))


def _sdk_options(parser):
    parser.add_argument(
        "--provider",
        choices=("deepseek", "openai"),
        help="Service provider (default: deepseek). Use DEEPSEEK_API_KEY or OPENAI_API_KEY.",
    )
    parser.add_argument("--cache-dir", type=Path, help="Memory cache (default: ~/.cache/pmm-video)")
    parser.add_argument(
        "--max-requests",
        type=int,
        help="Cap on all outbound requests, including retries",
    )
    parser.add_argument(
        "--no-asr",
        action="store_true",
        help="Skip audio transcription. Existing subtitles can still be read.",
    )
    parser.add_argument("--json", action="store_true", help="Write one JSON document to stdout")
    parser.add_argument("--verbose", action="store_true", help="Send execution details to stderr")


def _parser():
    try:
        release = version("pmm-video")
    except PackageNotFoundError:
        release = "source checkout"
    parser = argparse.ArgumentParser(
        prog="pmm-video",
        allow_abbrev=False,
        description="Build searchable video memory and ask questions about a video or directory.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""Examples:
  pmm-video build ./videos/ --dry-run --json
  pmm-video build ./videos/ --max-requests 100
  pmm-video ask meeting.mp4 "What did the team decide?" --verbose

Build and ask may send data to a paid service. Preview locally with build --dry-run.
Set DEEPSEEK_API_KEY, or use --provider openai with OPENAI_API_KEY.""",
    )
    parser.add_argument("--version", action="version", version=f"pmm-video {release}")
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("build", allow_abbrev=False, help="Build or reuse video memory")
    build.add_argument("video", type=Path, metavar="VIDEO", help="Video file or directory")
    build.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview locally without writing memory or calling a model",
    )
    _sdk_options(build)

    ask = commands.add_parser(
        "ask",
        allow_abbrev=False,
        help="Ask a question about a video or directory",
        description="Ask a free-form question about a video or directory.",
    )
    ask.add_argument("video", type=Path, metavar="VIDEO")
    ask.add_argument("prompt", metavar="QUESTION")
    _sdk_options(ask)
    return parser


def _parse(parser, argv):
    # argparse normally includes unknown switches and their values in errors.
    # Reject credential switches before diagnostics can echo the supplied key.
    for arg in argv:
        if arg == "--":
            break
        option = arg.partition("=")[0].casefold().replace("_", "-")
        if option.startswith("--") and option.endswith(
            ("-key", "-apikey", "-token", "-password", "-secret", "-credentials", "-authorization")
        ):
            parser.error("Use the provider's environment variable for credentials.")
    args = parser.parse_args(argv)
    if args.command == "ask" and not args.prompt.strip():
        parser.error('Use pmm-video ask VIDEO "QUESTION" with a non-empty question.')
    return args


def _run(args, summary):
    from .sdk import PMM

    agent = PMM(
        provider=args.provider or "deepseek",
        cache_dir=args.cache_dir,
        max_requests=args.max_requests,
        notice=_stderr,
        progress=_stderr,
    )
    asr = False if args.no_asr else "auto"
    if args.command == "build" and args.dry_run:
        plan = agent.preview(args.video, asr=asr)
        if args.json:
            _json(plan)
        else:
            print(f"Local preview of {plan['files']} file(s), {plan['duration']:.1f} seconds")
            print(f"Captions: {plan['cached']} cached, {plan['pending']} pending")
            print(
                f"Pending transcripts: {plan['asr']['pending']}, summaries: {plan['summaries']['pending']}"
            )
            for role, inputs in plan["build_inputs"].items():
                print(f"{role} would send {inputs} to {plan['services'][role]['destination']}.")
            if plan.get("damaged_units"):
                print(
                    f"Damaged cache units: {plan['damaged_units']}. Rebuilding may be billable."
                )
            for note in plan["unknowns"]:
                print(f"Unknown: {note}")
            print("No requests sent. No memory written.")
        return
    if args.command == "ask":
        # Validate the reader before paying for any missing writer work.
        agent.roles["root"].check("root")
    budget = Budget(args.max_requests)
    video = agent._load(args.video, asr=asr, budget=budget)
    summary["build_usage"] = video.usage
    if args.command == "build":
        if args.json:
            _json({"video": video.context["video"], **summary})
        else:
            print(
                f"Memory ready. {video.usage['api_calls']} requests, {video.usage['cache_hits']} cache hits."
            )
    else:
        try:
            result = video._ask(args.prompt, verbose=args.verbose, budget=budget)
        except KeyboardInterrupt as exc:
            exc.usage = video.last_usage
            raise
        if args.json:
            _json({**result.to_dict(), **summary})
        else:
            for warning in result.warnings:
                _stderr(f"PMM warning: {warning['tool']} failed ({warning['code']}).")
            print(result.answer)


def _error(args, summary, error, status=1):
    if args.json:
        _json({"error": error.to_dict(), **summary})
    _stderr(f"pmm-video [{error.code}] {error}")
    raise SystemExit(status)


def main(argv=None):
    parser = _parser()
    argv = sys.argv[1:] if argv is None else list(argv)
    if not argv:
        parser.print_help()
        return
    try:
        args = _parse(parser, argv)
    except SystemExit as exc:
        if exc.code == 2 and "--json" in argv:
            _json(
                {
                    "error": {
                        "code": "arguments",
                        "message": "Invalid command arguments. See stderr.",
                    }
                }
            )
        raise
    summary = {}
    try:
        _run(args, summary)
    except KeyboardInterrupt as interrupt:
        error = PMMError(
            "cancelled", "Operation interrupted. Resume with the same cache."
        )
        error.usage = getattr(interrupt, "usage", None)
        _error(args, summary, error, status=130)
    except PMMError as error:
        _error(args, summary, error)
    except (ValueError, OSError, sqlite3.Error) as error:
        if isinstance(error, sqlite3.Error):
            failure = PMMError(
                "cache", "Cannot read or update the local cache. Check its integrity and locks."
            )
        elif isinstance(error, OSError):
            failure = PMMError(
                "io", "Cannot access the video or cache. Check the path and permissions."
            )
        else:
            failure = PMMError("invalid_input", str(error))
        failure.usage = getattr(error, "usage", None)
        _error(args, summary, failure)


if __name__ == "__main__":
    main()
