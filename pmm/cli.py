"""Command-line entry points for PMM."""

import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path

from .agent import Agent, Question
from .evaluate import DEFAULT_CONCURRENCY, evaluate, load_questions
from .memory_store import Clip, MemoryStore
from .root import SGLangRoot
from .tools import Submodel


def _agent(args):
    root = SGLangRoot(args.root_url, args.root_model)
    submodel = (
        Submodel(args.submodel_url, model=args.submodel_model)
        if args.submodel_model is not None else Submodel(args.submodel_url)
    )
    return Agent(
        root, memory=MemoryStore(args.memory_dir, args.videos_dir), submodel=submodel,
        frame_cache=args.frame_cache,
    )


def _ask(args):
    options = {}
    for entry in args.option:
        letter, sep, text = entry.partition("=")
        if not sep or letter in options:
            raise ValueError("Use one --option LETTER=TEXT per option")
        options[letter] = text
    question = Question("ask", args.video_id, args.question, options, args.query_time)
    return asdict(asyncio.run(_agent(args).answer(question, trace_dir=args.trace_dir)))


def _evaluate(args):
    questions, labels = load_questions(args.questions)
    return asyncio.run(evaluate(questions, labels, _agent(args), args.out, concurrency=args.concurrency))


def _build_memory(args):
    from .memory import VideoSource, build_memory
    from .memory.asr import TextRecord

    sources = []
    base = args.videos.resolve().parent
    with args.videos.open(encoding="utf-8") as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                clips = [
                    Clip(base / row["path"], row["t0"], row["t1"]) for row in value["clips"]
                ]
                records = value.get("transcript")
                sources.append(VideoSource(
                    value["video_id"], clips,
                    None if records is None else [TextRecord(**row) for row in records],
                    value.get("profile", "general"),
                ))
            except (KeyError, TypeError, ValueError):
                raise ValueError(f"Invalid video source on line {number}") from None
    build_memory(sources, args.out, writer_url=args.writer_url, writer_model=args.writer_model,
                 asr=not args.no_asr)


def _inference_options(parser):
    parser.add_argument("--memory-dir", type=Path, required=True)
    parser.add_argument("--videos-dir", type=Path)
    parser.add_argument("--root-url", required=True)
    parser.add_argument("--root-model", required=True)
    parser.add_argument("--submodel-url", required=True)
    parser.add_argument("--submodel-model")
    parser.add_argument("--frame-cache", type=Path)


def main(argv=None):
    from .memory.writer import WRITER_MODEL

    parser = argparse.ArgumentParser(prog="pmm")
    subcommands = parser.add_subparsers(required=True)

    ask = subcommands.add_parser("ask", help="Answer one video question")
    _inference_options(ask)
    ask.add_argument("--video-id", required=True)
    ask.add_argument("--question", required=True)
    ask.add_argument("--option", action="append", required=True)
    ask.add_argument("--query-time", type=float)
    ask.add_argument("--trace-dir", type=Path)
    ask.set_defaults(handler=_ask)

    evaluation = subcommands.add_parser("eval", help="Evaluate a JSONL question set")
    _inference_options(evaluation)
    evaluation.add_argument("--questions", type=Path, required=True)
    evaluation.add_argument("--out", type=Path, required=True)
    evaluation.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY)
    evaluation.set_defaults(handler=_evaluate)

    memory = subcommands.add_parser("build-memory", help="Build video memory from a JSONL source list")
    memory.add_argument("--videos", type=Path, required=True)
    memory.add_argument("--out", type=Path, required=True)
    memory.add_argument("--writer-url", required=True)
    memory.add_argument("--writer-model", default=WRITER_MODEL)
    memory.add_argument("--no-asr", action="store_true")
    memory.set_defaults(handler=_build_memory)

    args = parser.parse_args(argv)
    try:
        result = args.handler(args)
    except (ValueError, OSError, TimeoutError) as exc:
        parser.exit(1, f"pmm: {exc}\n")
    if result is not None:
        print(json.dumps(result, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
