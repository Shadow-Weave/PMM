"""CLI contracts with synthetic media, scripted responses, and no network access."""

import json
from collections import deque

import httpx
import pytest
from pmm_video import PMM, PMMError
from pmm_video.cli import main


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "mock-only-key")
    monkeypatch.setenv("OPENAI_API_KEY", "mock-only-openai")
    calls = []
    replies = deque()

    def send(request):
        calls.append(request)
        assert b"mock-only-" not in request.content
        reply = replies.popleft()
        if isinstance(reply, httpx.Response):
            return reply
        if request.url.host == "api.openai.com":
            assert request.headers["authorization"] == "Bearer mock-only-openai"
            return httpx.Response(
                200,
                json={
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": reply}],
                        }
                    ],
                },
            )
        assert request.url.host == "api.deepseek.com"
        assert request.headers["authorization"] == "Bearer mock-only-key"
        return httpx.Response(
            200,
            json={"choices": [{"finish_reason": "stop", "message": {"content": reply}}]},
        )

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )
    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda **kw: async_client(transport=httpx.MockTransport(send), **kw),
    )
    return calls, replies


@pytest.mark.parametrize("stage", ["SETUP", "METADATA"])
def test_monty_control_errors_are_safe_json(
    stage, endpoint, video, tmp_path, monkeypatch, capsys
):
    from pmm_video import isolated

    monkeypatch.setattr(
        isolated, stage, "raise MemoryError('synthetic-sensitive-error')"
    )
    endpoint[1].extend(["caption", "```repl\nprint(1)\n```"])
    with pytest.raises(SystemExit) as error:
        main(["ask", str(video), "q", "--cache-dir", str(tmp_path), "--json"])
    assert error.value.code == 1
    output = capsys.readouterr()
    assert json.loads(output.out)["error"]["code"] == "memory_limit"
    assert "Traceback" not in output.err + output.out
    assert "synthetic-sensitive-error" not in output.err + output.out
    assert len(endpoint[0]) == (1 if stage == "SETUP" else 2)


def test_help_and_version_are_local(capsys, endpoint):
    main([])
    intro = capsys.readouterr()
    assert "build" in intro.out and "ask" in intro.out and "demo" not in intro.out
    for opt in ("--help", "--version"):
        with pytest.raises(SystemExit) as done:
            main([opt])
        assert done.value.code == 0
        out = capsys.readouterr()
        assert not out.err
        assert out.out == intro.out if opt == "--help" else "0.2.0" in out.out
    assert not endpoint[0]


@pytest.mark.parametrize(
    "args",
    [
        ["demo"],
        ["ask", "file.mp4"],
        ["ask", "file.mp4", "question", "--option", "A=Circle"],
        ["ask", "file.mp4", "question", "--trace-dir", "."],
        ["ask", "file.mp4", "question", "--root-url", "http://localhost:1"],
        ["ask", "--video-id", "id", "--provider", "openai"],
        ["ask", "file.mp4", "question", "--api-key", "private-argument"],
        ["build", "file.mp4", "--api-key=private-argument"],
        ["ask", "file.mp4", " ", "--cache-dir", "."],
    ],
)
def test_reject_mixed_or_invalid_inputs(args, endpoint, capsys):
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 2
    out = capsys.readouterr()
    assert not out.out and out.err and "private-argument" not in out.err
    assert not endpoint[0]


def test_preview_matches_sdk_and_does_not_warm_cache(
    video, tmp_path, monkeypatch, capsys, endpoint
):
    cache = tmp_path / "test cache"
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    args = [
        "build",
        str(video.parent),
        "--cache-dir",
        str(cache),
        "--dry-run",
        "--json",
    ]
    main(args)
    result = capsys.readouterr()
    assert json.loads(result.out) == PMM(cache_dir=cache).preview(video.parent)
    assert not cache.exists() and not endpoint[0]
    with pytest.raises(SystemExit) as error:
        main(["ask", str(video), "q", "--cache-dir", str(cache), "--json"])
    assert error.value.code == 1
    err = capsys.readouterr()
    assert json.loads(err.out)["error"]["code"] == "credentials" and "DEEPSEEK_API_KEY" in err.err
    assert not cache.exists() and not endpoint[0]


def test_build_previews_and_cache_reuse(video, tmp_path, endpoint, capsys, monkeypatch):
    calls, replies = endpoint
    replies.append("A square.")
    args = [
        "build",
        str(video),
        "--json",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--provider",
        "openai",
        "--no-asr",
    ]
    main(args)
    built = capsys.readouterr()
    assert json.loads(built.out)["build_usage"]["api_calls"] == 1
    assert "billable" in built.err
    assert len(calls) == 1 and calls[0].url.path == "/v1/responses"
    monkeypatch.delenv("OPENAI_API_KEY")
    main([*args, "--dry-run"])
    preview = json.loads(capsys.readouterr().out)
    assert preview["pending"] == preview["api_calls"] == 0
    main(args)
    reused = capsys.readouterr()
    assert json.loads(reused.out)["build_usage"]["cache_hits"] >= 1
    assert len(calls) == 1 and "billable" not in reused.err


def test_service_error_is_safe_and_structured(video, tmp_path, endpoint, capsys):
    calls, replies = endpoint
    replies.append(httpx.Response(401, text="private-service-body"))
    with pytest.raises(SystemExit) as exc:
        main(["build", str(video), "--json", "--cache-dir", str(tmp_path / "cache")])
    assert exc.value.code == 1
    result = capsys.readouterr()
    failure = json.loads(result.out)["error"]
    assert (
        failure["code"] == "credentials"
        and failure["role"] == "writer"
        and failure["status"] == 401
    )
    assert failure["usage"]["api_calls"] == len(calls) == 1
    assert "private-service-body" not in repr(result) and "mock-only-key" not in repr(result)


@pytest.mark.parametrize("response_status", [200, 503])
def test_interrupted_build_stops_retries_and_keeps_completed_work(
    response_status, tmp_path, monkeypatch, capsys
):
    from concurrent.futures import Future
    from threading import Event

    from pmm_video import media

    source = tmp_path / "source.mp4"
    source.touch()
    monkeypatch.setattr(media, "probe", lambda _: (4, False))
    monkeypatch.setattr(
        media, "sample", lambda *_args, **_kwargs: iter([(0, b"frame")])
    )
    monkeypatch.setenv("DEEPSEEK_API_KEY", "fixture-key")
    entered, release = Event(), Event()
    sent = []

    def send(request):
        sent.append(request)
        if len(sent) == 1:
            entered.set()
            assert release.wait(2)
            if response_status == 503:
                return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {"finish_reason": "stop", "message": {"content": "A square."}}
                ]
            },
        )

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )
    original_result = Future.result

    def interrupt_once(future, *args, **kwargs):
        if not release.is_set():
            assert entered.wait(2)
            release.set()
            raise KeyboardInterrupt
        return original_result(future, *args, **kwargs)

    monkeypatch.setattr(Future, "result", interrupt_once)
    args = [
        "build",
        str(source),
        "--json",
        "--no-asr",
        "--max-requests",
        "2",
        "--cache-dir",
        str(tmp_path / "cache"),
    ]
    with pytest.raises((SystemExit, KeyboardInterrupt)) as exit_info:
        main(args)
    interrupted = capsys.readouterr()
    assert len(sent) == 1
    assert isinstance(exit_info.value, SystemExit) and exit_info.value.code == 130
    error = json.loads(interrupted.out)["error"]
    assert error["code"] == "cancelled" and error["usage"]["api_calls"] == 1
    assert error["usage"]["failed"] == int(response_status == 503)
    assert "same cache" in interrupted.err

    main(args)
    resumed = json.loads(capsys.readouterr().out)
    assert resumed["build_usage"]["api_calls"] == int(response_status == 503)
    assert len(sent) == 1 + int(response_status == 503)


def test_ask_and_build_share_one_request_limit(video, tmp_path, endpoint, capsys):
    calls, replies = endpoint
    args = [
        "ask",
        str(video),
        "What color?",
        "--json",
        "--cache-dir",
        str(tmp_path / "cache"),
        "--max-requests",
        "1",
        "--no-asr",
        "--verbose",
    ]
    replies.append("A blue square.")
    with pytest.raises(SystemExit) as exc:
        main(args)
    assert exc.value.code == 1
    failed = json.loads(capsys.readouterr().out)
    assert failed["error"]["code"] == "request_limit"
    assert failed["build_usage"]["api_calls"] == len(calls) == 1
    replies.append("```repl\nanswer['content']='蓝色'\nanswer['ready']=True\n```")
    main(args)
    result = capsys.readouterr()
    value = json.loads(result.out)
    assert value["answer"] == "蓝色" and value["references"] == []
    assert value["usage"]["api_calls"] == 1 and value["build_usage"]["api_calls"] == 0
    assert len(calls) == 2 and "billable" in result.err and "answer" in result.err
    assert all(r.url.path == "/v1/chat/completions" for r in calls)


@pytest.mark.parametrize("command", ["eval", "build-memory", "ask"])
def test_no_research_commands_or_options(command, endpoint, capsys):
    with pytest.raises(SystemExit) as err:
        main([command, "--memory-dir", ".", "--option", "A=circle", "--question", "q"])
    assert err.value.code == 2
    assert not endpoint[0] and not capsys.readouterr().out


@pytest.mark.parametrize(
    ("options", "code", "exit_status"),
    [
        (["build", "missing.mp4", "--dry-run"], "io", 1),
        (["build", "missing.mp4", "--max-requests", "0"], "invalid_input", 1),
        (["build", "missing.mp4", "--max-requests", "bad"], "arguments", 2),
        (["ask", "missing.mp4", "q", "--memory-dir", "."], "arguments", 2),
        (["build", "missing.mp4", "--api-key=private-argument"], "arguments", 2),
    ],
)
def test_json_failure_stays_parseable(options, code, exit_status, tmp_path, capsys, endpoint):
    cache = tmp_path / "cache"
    with pytest.raises(SystemExit) as exc:
        main([*options, "--cache-dir", str(cache), "--json"])
    result = capsys.readouterr()
    assert exc.value.code == exit_status
    assert json.loads(result.out)["error"]["code"] == code
    assert result.err and "private-argument" not in repr(result)
    assert not cache.exists() and not endpoint[0]


def test_plain_build_and_ask_on_a_directory(video, tmp_path, capsys, endpoint):
    calls, replies = endpoint
    directory = tmp_path / "会议 片段"
    directory.mkdir()
    video.rename(directory / "片段 1.mp4")
    options = ["--cache-dir", str(tmp_path / "缓存 1")]
    replies.extend(["Blue square.", "```repl\nanswer['content']='蓝色'\nanswer['ready']=True\n```"])
    main(["build", str(directory), "--dry-run", *options])
    preview = capsys.readouterr()
    assert "No requests sent" in preview.out and not calls
    main(["build", str(directory), *options])
    assert "Memory ready" in capsys.readouterr().out and len(calls) == 1
    main(["ask", str(directory), "什么颜色？", *options])
    result = capsys.readouterr()
    assert result.out == "蓝色\n"
    assert "billable" in result.err and "answer[" not in result.err
    assert len(calls) == 2
    assert all(r.url.path == "/v1/chat/completions" for r in calls)


def test_no_asr_disables_real_audio_and_verbose_is_separate(video, tmp_path, endpoint, capsys):
    import shutil
    import subprocess

    av = tmp_path / "with audio.mp4"
    subprocess.run(
        [
            shutil.which("ffmpeg"),
            "-loglevel",
            "error",
            "-i",
            str(video),
            "-f",
            "lavfi",
            "-i",
            "sine=d=4",
            "-c:v",
            "copy",
            str(av),
        ],
        check=True,
    )
    calls, replies = endpoint
    cache = tmp_path / "cache"
    options = ["--json", "--cache-dir", str(cache), "--no-asr"]
    main(["build", str(av), "--dry-run", *options])
    assert not json.loads(capsys.readouterr().out)["needs_asr"]
    replies.extend(
        [
            "A table.",
            "```python\nfirst=context['caption_10s'][0]\nprint(first['text'])\n```",
            "```repl\nanswer['content']=see(0,2,'Describe',source=first['source'])\nanswer['ready']=True\n```",
            "A blue table.",
        ]
    )
    main(["ask", str(av), "What do you see?", "--verbose", *options])
    result = capsys.readouterr()
    parsed = json.loads(result.out)
    assert parsed["answer"] == "A blue table." and parsed["turns"] == 2
    assert parsed["references"][0]["video"] == av.name
    assert parsed["usage"]["api_calls"] == 3 and parsed["build_usage"]["api_calls"] == 1
    assert len(calls) == 4 and all(r.url.path.endswith("/chat/completions") for r in calls)
    assert "first=context" in result.err and "Observation" in result.err and "see(" in result.err
    assert "A table." in result.err and "mock-only-key" not in repr(result)


@pytest.mark.parametrize(
    "option", ["--openai-api-key", "--deepseek_api_key", "--access-token", "--apiKey"]
)
@pytest.mark.parametrize("inline", [False, True])
def test_unknown_credential_flags_never_echo_values(option, inline, endpoint, capsys):
    value = "synthetic-secret-argument"
    flags = [f"{option}={value}"] if inline else [option, value]
    with pytest.raises(SystemExit) as exit_info:
        main(["ask", "movie.mp4", "What happened?", "--json", *flags])
    result = capsys.readouterr()
    assert exit_info.value.code == 2 and json.loads(result.out)["error"]["code"] == "arguments"
    assert value not in repr(result) and not endpoint[0]


def test_partial_tool_failure_is_visible_in_plain_output(video, tmp_path, endpoint, capsys):
    _, replies = endpoint
    replies.extend(
        [
            "A square.",
            "```repl\nprint(llm_query('known'))\nprint(see(0, 1, 'color?'))\nanswer['content']='The shape is square.'\nanswer['ready']=True\n```",
            "A square.",
            httpx.Response(400, text="sensitive detail"),
        ]
    )
    main(["ask", str(video), "What is it?", "--cache-dir", str(tmp_path / "cache")])
    result = capsys.readouterr()
    assert result.out.strip() == "The shape is square."
    assert "see" in result.err and "http" in result.err and "warning" in result.err.lower()
    assert "sensitive detail" not in result.err


@pytest.mark.parametrize("options", [[], ["--dry-run"]])
def test_corrupt_database_stays_structured(video, tmp_path, options, capsys, endpoint):
    cache = tmp_path / "cache"
    (cache / "pmm-v2").mkdir(parents=True)
    (cache / "pmm-v2" / "cache.sqlite3").write_bytes(b"synthetic bad database")
    with pytest.raises(PMMError) as caught:
        PMM(cache_dir=cache).preview(video)
    assert caught.value.code == "cache"
    with pytest.raises(SystemExit) as status:
        main(["build", str(video), "--json", "--cache-dir", str(cache), *options])
    output = capsys.readouterr()
    assert status.value.code == 1 and json.loads(output.out)["error"]["code"] == "cache"
    assert not endpoint[0] and "Traceback" not in output.err


@pytest.mark.parametrize("error", [ValueError, OSError])
def test_local_error_preserves_prior_usage(video, tmp_path, endpoint, capsys, monkeypatch, error):
    from pmm_video.cache import Cache

    def fail(*args, **kwargs):
        raise error("Synthetic write failure")

    monkeypatch.setattr(Cache, "publish", fail)
    calls, replies = endpoint
    replies.append("A square.")
    with pytest.raises(SystemExit):
        main(["build", str(video), "--json", "--cache-dir", str(tmp_path / "cache")])
    result = json.loads(capsys.readouterr().out)
    assert result["error"]["usage"]["api_calls"] == len(calls) == 1
