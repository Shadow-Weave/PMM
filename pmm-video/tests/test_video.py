"""Real decoder, memory and interpreter; only the HTTP provider is simulated."""

import asyncio
import io
import json
import shutil
import sqlite3
import subprocess
import wave
from collections import deque

import httpx
import pytest
from pmm_video import PMM, Limits, PMMError, media


def repl(code, fence="repl"):
    marker = chr(96) * 3
    return f"{marker}{fence}\n{code}\n{marker}"


def submit(value):
    return repl(f'answer["content"] = {value!r}\nanswer["ready"] = True')


@pytest.fixture
def sandbox(monkeypatch, tmp_path):
    events, requests, replies = [], [], deque()
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-only-private")

    def send(request):
        assert request.url.host == "api.deepseek.com"
        assert request.url.scheme == "https"
        assert request.headers["authorization"] == "Bearer test-only-private"
        assert b"test-only-private" not in request.content
        assert str(tmp_path).encode() not in request.content
        events.append("sent")
        requests.append(request)
        reply = replies.popleft()
        if isinstance(reply, httpx.Response):
            return reply
        if request.url.path == "/v1/tools/asr":
            assert b"RIFF" in request.content
            return httpx.Response(200, json={"text": reply})
        assert request.url.path == "/v1/chat/completions"
        data = json.loads(request.content)
        assert data["model"] == "deepseek-flash"
        assert data["thinking"] == {"type": "disabled"}
        return httpx.Response(
            200,
            json={
                "choices": [{"finish_reason": "stop", "message": {"content": reply}}],
                "usage": {"prompt_tokens": 7, "completion_tokens": 4},
            },
        )

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(send), **kw)
    )
    async_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: async_client(transport=httpx.MockTransport(send), **kw)
    )
    return PMM(cache_dir=tmp_path, notice=events.append), events, requests, replies


def test_true_multiturn_and_restart(video, tmp_path, sandbox, capsys):
    agent, events, requests, replies = sandbox
    replies.extend(
        [
            "A parcel",
            repl(
                'hits = [r for r in context["caption_10s"] if "parcel" in r["text"]]\nprint(len(hits))'
            ),
            repl('r = hits[0]\nprint(see(r["t0"], r["t1"], "What color?"))', "python"),
            "Blue",
            submit("蓝色。"),
        ]
    )
    plan = agent.preview(video)
    assert plan["pending"] == 1 and not requests and not events
    clip = agent.load(video)
    result = clip.ask("什么颜色？", verbose=True)
    assert result.turns == 3
    assert "hits" in capsys.readouterr().err
    assert str(result) == "蓝色。" and result.answer == str(result)
    assert result.usage["api_calls"] == 4 and result.usage["input_tokens"] == 28
    assert clip.usage["api_calls"] == 1
    (ref,) = result.references
    assert (ref["start"], ref["end"], ref["sample_times"]) == (0, 4, [0, 1, 2, 3])
    assert ref["video"] == video.name
    assert events[0] != "sent"
    assert len(requests) == 5
    assert requests[0].content.count(b"data:image/png;base64") == 4
    assert b"data:image/png" not in requests[1].content
    assert b"Blue" in requests[-1].content
    assert b"A parcel" not in requests[1].content
    assert b"option letter" not in requests[1].content
    assert b"test-only-private" not in (tmp_path / "pmm-v2" / "cache.sqlite3").read_bytes()

    replies.append(
        repl('answer["content"] = str(len(context["caption_10s"]))\nanswer["ready"] = True')
    )
    again = PMM(cache_dir=tmp_path).load(video)
    assert again.usage["api_calls"] == 0
    assert again.ask("Count").answer == "1"
    assert len(requests) == 6 and b"Blue" not in requests[-1].content


def test_audio_resume_and_cache(video, tmp_path, sandbox, monkeypatch):
    _, events, requests, replies = sandbox
    path = tmp_path / "audio.mp4"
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
            str(path),
        ],
        check=True,
    )
    with wave.open(io.BytesIO(next(media.audio_windows(path, 10)))) as w:
        assert (w.getnchannels(), w.getframerate(), w.getsampwidth()) == (1, 16000, 2)
    agent = PMM(cache_dir=tmp_path, max_requests=1, notice=events.append)
    replies.append("测试语音")
    with pytest.raises(PMMError, match="limit") as failure:
        agent.load(path)
    assert failure.value.usage["api_calls"] == 1
    assert len(requests) == 1 and requests[0].url.path.endswith("/asr")
    replies.append("A parcel")
    clip = agent.load(path)
    assert len(requests) == 2 and requests[-1].url.path.endswith("/completions")
    assert clip.search("语音") and clip.search("PARCEL")
    replies.append("Visual only")
    silent = agent.load(path, asr=False)
    assert not silent.search("语音") and len(requests) == 3
    monkeypatch.delenv("DEEPSEEK_API_KEY")
    local = PMM(cache_dir=tmp_path).load(path)
    assert local.read(0, 1)
    with pytest.raises(PMMError, match="DEEPSEEK_API_KEY"):
        local.ask("why?")
    with path.open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="changed"):
        clip.frames(0, 1)


def test_text_only_has_no_implicit_references(video, sandbox):
    agent, _, _, replies = sandbox
    replies.extend(
        [
            "Visible",
            repl('print(context["sources"][0]["id"])'),
            submit("Nothing else can be inferred."),
        ]
    )
    result = agent.load(video).ask("what happened?")
    assert not result.references
    json.dumps(result.to_dict())


def test_isolated_batch_correct_source_and_partial_failure(tmp_path, video, sandbox):
    agent, _, req, replies = sandbox
    other = tmp_path / video.name
    shutil.copy(video, other)
    replies.append("A parcel")
    clip = agent.load([video, other])
    target = clip.context["sources"][1]["id"]
    replies.extend(
        [
            repl(
                'b=context["sources"][1]["id"]\nprint(see_batched([(0,1,"no source"),(0,2,"look",b),(1,2,"bad","absent")]))'
            ),
            "second file",
            submit("The second recording."),
        ]
    )
    result = clip.ask("which one?")
    (ref,) = result.references
    assert ref["source_id"] == target
    assert len(result.warnings) == 2
    assert result.usage["roles"]["submodel"]["api_calls"] == 1
    assert b"second file" in req[-1].content
    assert req[-1].content.count(b"invalid_interval_or_source") == 2


def test_continuous_query_returns_local_references(tmp_path, video, sandbox):
    agent, _, _, replies = sandbox
    other = tmp_path / "b.mp4"
    shutil.copy(video, other)
    replies.extend(["detail", "summary"])
    clip = agent.load([video, other], timeline="continuous")
    replies.extend([repl('print(see(3, 5, "Boundary?"))'), "boundary", submit("Both")])
    refs = clip.ask("where?").references
    assert [(x["video"], x["start"], x["end"]) for x in refs] == [
        (video.name, 3, 4),
        ("b.mp4", 0, 1),
    ]


def test_recovery_and_only_first_block(video, sandbox):
    agent, _, requests, replies = sandbox
    replies.extend(
        [
            "detail",
            repl("print(missing)") + "\n" + submit("not executed"),
            repl("print(llm_query('text task'))"),
            "ok",
            submit("done"),
        ]
    )
    result = agent.load(video).ask("what?")
    assert result.answer == "done"
    assert b"NameError" in requests[2].content
    assert b"Ignored 1" in requests[2].content
    assert b"ok" in requests[-1].content


def test_errors_cannot_become_answers_or_escape(video, sandbox, capsys):
    agent, _, requests, replies = sandbox
    replies.extend(
        [
            "detail",
            repl('print(see(0,1,"check"))'),
            httpx.Response(400, text="secret-marker"),
            submit("I do not know."),
        ]
    )
    with pytest.raises(PMMError) as failure:
        agent.load(video).ask("check", verbose=True)
    assert failure.value.code == "tool_error"
    assert b"secret-marker" not in requests[-1].content
    assert "secret-marker" not in capsys.readouterr().err


@pytest.mark.parametrize(
    "reply,code",
    [
        ("plain text", "no_submission"),
        (repl("print('not yet')"), "turn_limit"),
        (repl("import os"), "execution"),
        (repl("answer['content']='still open'"), "turn_limit"),
        (httpx.Response(200, json={"choices": [{"finish_reason": "length"}]}), "output_limit"),
    ],
)
def test_termination_reasons(video, tmp_path, sandbox, reply, code):
    _, _, requests, replies = sandbox
    agent = PMM(cache_dir=tmp_path, limits=Limits(turns=1))
    replies.extend(["detail", reply])
    with pytest.raises(PMMError) as exc:
        agent.load(video).ask("inspect")
    assert exc.value.code == code
    assert len(requests) == 2


def test_question_reduces_long_observation_to_fit_context(video, sandbox):
    agent, _, requests, replies = sandbox
    replies.extend(["clip", repl("print('蓝' * 20000)"), submit("blue")])
    result = agent.load(video).ask("color?")
    assert result.answer == "blue" and result.turns == 2
    messages = json.loads(requests[-1].content)["messages"]
    follow_up = messages[-1]["content"]
    assert "蓝" in follow_up and "[truncated]" in follow_up and "Turn 2/" in follow_up
    assert "\ufffd" not in follow_up
    assert sum(len(m["content"].encode()) + 32 for m in messages) + 4096 <= 65536


@pytest.mark.parametrize(("char", "reads"), [("蓝", 2), ("a", 4)])
def test_later_reads_reclaim_old_observations(video, sandbox, char, reads):
    agent, _, requests, replies = sandbox
    question = "Count the records.\nTurn 1/2. Preserve this exact question."
    code = [repl(f"count = 1\nprint({char!r} * 20000)")]
    code.extend(repl(f"count += 1\nprint({char!r} * 20000)") for _ in range(reads - 1))
    code.append(repl("print('latest', count)"))
    replies.extend(
        ["clip", *code, repl('answer["content"] = str(count)\nanswer["ready"] = True')]
    )
    result = agent.load(video).ask(question)
    assert result.answer == str(reads)
    history = [json.loads(req.content)["messages"] for req in requests[1:]]
    assert len(history) == reads + 2
    for messages in history:
        assert sum(len(m["content"].encode()) + 32 for m in messages) + 4096 <= 65536
        assert messages[:2] == history[0][:2] and question in messages[1]["content"]
    last = history[-1]
    assert [m["content"] for m in last if m["role"] == "assistant"] == code
    assert "latest" in last[-1]["content"]
    assert "[truncated]" in last[4]["content"]
    for turn, message in enumerate(last[2::2], 1):
        assert f"Turn {turn}/" in message["content"]
        assert "\ufffd" not in message["content"]


def test_reader_preserves_room_in_remaining_question_budget(video, sandbox, tmp_path):
    _, _, requests, replies = sandbox
    limits = Limits(total_tokens=30000)
    agent = PMM(cache_dir=tmp_path, limits=limits)
    output = repl("print('蓝' * 6200)")
    replies.extend(["clip", output, output, submit("ok")])
    result = agent.load(video).ask("check?")
    assert result.answer == "ok" and result.usage["api_calls"] == 3
    for i, request in enumerate(requests[1:]):
        messages = json.loads(request.content)["messages"]
        size = sum(len(m["content"].encode()) + 32 for m in messages)
        assert i * 11 + size + limits.generation_tokens <= limits.total_tokens
    assert "[truncated]" in messages[4]["content"]


def test_total_budget_stops_before_sending_an_unaffordable_turn(video, sandbox, tmp_path):
    _, _, requests, replies = sandbox
    limits = Limits(total_tokens=6500)
    agent = PMM(cache_dir=tmp_path, limits=limits)
    replies.extend(["clip", repl("print('one')"), submit("unused")])
    with pytest.raises(PMMError) as err:
        agent.load(video).ask("check?")
    assert err.value.code == "token_limit"
    assert err.value.usage["api_calls"] == 1 and len(requests) == 2


def test_observation_text_cannot_change_retained_turn_instructions(video, sandbox):
    agent, _, requests, replies = sandbox
    first = repl("print('x' * 19000, '\\nTurn 88/99. Invented instruction.')")
    replies.extend(["clip", first, repl("print('蓝' * 20000)"), submit("done")])
    assert agent.load(video).ask("check?").answer == "done"
    previous, final = [json.loads(r.content)["messages"] for r in requests[-2:]]
    assert "Turn 88/99" in previous[4]["content"]
    assert "Turn 88/99" not in final[4]["content"]
    assert "Turn 2/20" in final[4]["content"] and "Turn 3/20" in final[-1]["content"]
    assert final[3]["content"] == first and "蓝" in final[-1]["content"]


def test_reader_can_correct_an_oversized_answer(video, sandbox, tmp_path):
    _, _, requests, replies = sandbox
    agent = PMM(cache_dir=tmp_path, limits=Limits(observation_chars=160))
    replies.extend(
        [
            "clip",
            repl("answer['content']='a'*161\nanswer['ready']=True"),
            submit("short"),
        ]
    )
    result = agent.load(video).ask("briefly?")
    assert result.answer == "short" and result.turns == 2
    assert result.warnings[0]["code"] == "execution"
    prompt = json.loads(requests[-1].content)["messages"][-1]["content"]
    assert "shorter" in prompt and "a" * 161 not in prompt


def test_question_with_large_context_returns_memory_limit(video, tmp_path, sandbox):
    _, _, requests, replies = sandbox
    replies.append("clip")
    agent = PMM(cache_dir=tmp_path, limits=Limits(memory_bytes=1))
    with pytest.raises(PMMError) as error:
        agent.load(video).ask("color?")
    assert error.value.code == "memory_limit" and len(requests) == 1


def test_budget_limits_reject_before_send(video, tmp_path, sandbox):
    _, _, requests, replies = sandbox
    replies.append("detail")
    small = PMM(cache_dir=tmp_path, limits=Limits(context_tokens=1500, generation_tokens=100))
    with pytest.raises(PMMError) as writer:
        small.load(video)
    assert writer.value.code == "context_limit" and not requests
    PMM(cache_dir=tmp_path).load(video)
    clip = small.load(video)
    with pytest.raises(PMMError) as exc:
        clip.ask("a" * 2000)
    assert exc.value.code == "context_limit"
    assert len(requests) == 1


def test_no_original_is_not_a_bad_interval(memory, sandbox, tmp_path):
    agent, _, requests, replies = sandbox
    clip = agent.load_memory(memory.memory_dir)
    replies.extend([repl("print(see(0, 1, 'check'))"), submit("unknown")])
    with pytest.raises(PMMError) as exc:
        clip.ask("What color?")
    assert exc.value.code == "tool_error"
    assert exc.value.details[0]["code"] == "missing_video"
    assert "rebind" in str(exc.value).lower() and len(requests) == 2
    assert b"missing_video" in requests[-1].content
    assert str(tmp_path) not in json.dumps(exc.value.to_dict())


def test_reader_explains_where_the_summary_fields_live(memory, sandbox):
    agent, _, requests, replies = sandbox
    clip = agent.load_memory(memory.memory_dir)
    lookup = 'print(context["video"]["timeline"], len(context["sources"]))'
    replies.extend([repl(lookup), submit("One recording.")])
    result = clip.ask("How many recordings?")
    instructions = json.loads(requests[0].content)["messages"][0]["content"]
    assert lookup in instructions
    assert "legacy 1" in json.loads(requests[1].content)["messages"][-1]["content"]
    assert not result.warnings


def test_failed_program_preserves_safe_diagnostics(memory, sandbox, tmp_path):
    _, _, requests, replies = sandbox
    clip = PMM(cache_dir=tmp_path, limits=Limits(turns=1)).load_memory(memory.memory_dir)
    replies.append(repl("raise ValueError('private text')"))
    with pytest.raises(PMMError) as failure:
        clip.ask("How many?")
    assert failure.value.code == "execution" and len(requests) == 1
    detail = failure.value.details[0]
    assert detail["code"] == "execution" and detail["turn"] == 1
    assert "private text" not in json.dumps(failure.value.to_dict())
    # The ready transition publishes the answer before a later exception.
    replies.append(repl("answer['content']='ok'\nanswer['ready']=True\n1 / 0"))
    result = clip.ask("How many?")
    assert result.answer == "ok" and result.warnings[0]["code"] == "execution"


def test_bad_cache_recovery_is_visible_before_rebilling(video, sandbox, tmp_path):
    agent, notices, requests, replies = sandbox
    replies.append("first")
    cold = agent.preview(video)
    assert cold["damaged_units"] == 0
    agent.load(video)
    with sqlite3.connect(tmp_path / "pmm-v2" / "cache.sqlite3") as db:
        assert db.execute("UPDATE units SET value='corrupt'").rowcount == 1
    notices.clear()
    recovery = agent.preview(video)
    assert recovery["damaged_units"] == 1 and recovery["pending"] == 1
    assert len(requests) == 1 and not notices
    replies.append("repaired")
    assert agent.load(video).usage["api_calls"] == 1
    assert "damaged" in notices[0].lower() and notices[-1] == "sent"
    assert agent.preview(video)["damaged_units"] == 0


def test_append_checks_ambiguous_unbound_copy_across_caches(video, sandbox, tmp_path):
    agent, _, requests, replies = sandbox
    saved = tmp_path / "saved"
    replies.append("first")
    agent.load(video).save(saved)
    other = PMM(cache_dir=tmp_path / "another")
    restored = other.load_memory(saved)
    sid = restored.context["sources"][0]["id"]
    with pytest.raises(ValueError, match="Rebind"):
        restored.add(video)
    assert len(requests) == 1 and len(restored.context["sources"]) == 1
    bound = other.load_memory(saved, sources={sid: video})
    with pytest.raises(ValueError, match="Duplicate"):
        bound.add(video)
    copy = tmp_path / "separate.mp4"
    shutil.copy(video, copy)
    replies.append("first")
    bound.add(copy)
    assert len({s["id"] for s in bound.context["sources"]}) == 2


def test_stamp_sampling_and_frame_cap(video, sandbox):
    agent, _, requests, replies = sandbox
    assert [t for t, _ in media.sample(video, 0, 4, limit=2)] == [0, 2]
    assert [t for t, _ in media.sample(video, 1.5, 3)] == [1.5, 2.5]
    replies.extend(["detail", "evidence"])
    clip = agent.load(video)
    with pytest.raises(ValueError):
        clip.see(-1, -0.25)
    assert clip.see(1, 3) == "evidence"
    assert clip.last_usage["api_calls"] == 1
    assert requests[-1].content.count(b"data:image/png;base64") == 2


def test_notebook_and_async(video, sandbox):
    agent, _, _, replies = sandbox
    replies.extend(["detail", submit("first"), submit("second")])
    clip = agent.load(video)

    async def work():
        assert clip.ask("1").answer == "first"
        assert (await clip.aask("2")).answer == "second"

    asyncio.run(work())


def test_observation_limit_includes_notice_and_prefix(video, sandbox, tmp_path):
    _, _, requests, replies = sandbox
    replies.extend(["caption", repl("print('蓝'*500)") + "\n" + submit("skip"), submit("ok")])
    clip = PMM(cache_dir=tmp_path, limits=Limits(observation_chars=80)).load(video)
    assert clip.ask("Color?").answer == "ok"
    followup = json.loads(requests[-1].content)["messages"][-1]["content"]
    feedback = followup.split("\nTurn 2/")[0]
    assert len(feedback) <= 80 and "truncated" in feedback and "Ignored 1" in feedback


def test_simultaneous_additions_commit_to_the_latest_snapshot(
    video, tmp_path, sandbox, monkeypatch
):
    import threading
    from concurrent.futures import ThreadPoolExecutor

    from pmm_video.library import Collection

    agent, _, _, replies = sandbox
    replies.append("A")
    clip = agent.load(video)
    b, c = tmp_path / "b.mp4", tmp_path / "c.mp4"
    shutil.copy(video, b)
    shutil.copy(video, c)
    started = threading.Event()
    second = threading.Event()
    original = Collection.add

    def observed(collection, path, *args, **kwargs):
        if path == b:
            started.set()
            second.wait(0.15)
        else:
            second.set()
        return original(collection, path, *args, **kwargs)

    monkeypatch.setattr(Collection, "add", observed)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(clip.add, b)
        assert started.wait(2)
        last = pool.submit(clip.add, c)
        first.result(timeout=5)
        last.result(timeout=5)
    assert [s["name"] for s in clip.context["sources"]] == [video.name, b.name, c.name]


def test_question_keeps_the_snapshot_it_started_with(video, tmp_path, sandbox, monkeypatch):
    from pmm_video.cloud import Operations

    agent, _, _, replies = sandbox
    replies.extend(
        ["A", repl("answer['content']=see(0,1,'first')\nanswer['ready']=True"), "from A"]
    )
    clip = agent.load(video)
    other = tmp_path / "b.mp4"
    shutil.copy(video, other)
    original = Operations.achat
    started = asyncio.Event()
    release = asyncio.Event()

    async def paused(ops, *args, **kwargs):
        started.set()
        await release.wait()
        return await original(ops, *args, **kwargs)

    monkeypatch.setattr(Operations, "achat", paused)

    async def run():
        ask = asyncio.create_task(clip.aask("first?"))
        await asyncio.wait_for(started.wait(), timeout=3)
        await asyncio.to_thread(clip.add, other)
        release.set()
        return await ask

    result = asyncio.run(run())
    assert len(clip.context["sources"]) == 2
    assert result.answer == "from A" and result.references[0]["video"] == video.name


def test_checked_lookups_reject_partial_bounds_before_decode(video, tmp_path, sandbox, monkeypatch):
    agent, _, requests, replies = sandbox
    other = tmp_path / "b.mp4"
    shutil.copy(video, other)
    replies.extend(["frame", "summary"])
    clip = agent.load([video, other], timeline="continuous")
    sid = clip.context["sources"][0]["id"]
    bad = [
        (-1, 1, None),
        (7, 9, None),
        (3, 5, sid),
        (1, 1, None),
        (0, 1, "other"),
        (10**400, 2, None),
    ]
    calls = []
    original = media.sample

    def track(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(media, "sample", track)
    for a, b, source in bad:
        with pytest.raises(ValueError):
            clip.see(a, b, source=source)
    assert not calls
    replies.extend(
        [
            repl(
                "a=context['sources'][0]['id']\nprint(see_batched([(-1,1,'bad'),(3,5,'wrong',a),(10**400,4,'huge'),(7,9,'late'),(3,5,'ok')]))"
            ),
            "boundary",
            submit("Both"),
        ]
    )
    result = clip.ask("Across?")
    assert len(result.warnings) == 4 and len(calls) == 2
    assert len(result.references) == 2 and result.usage["roles"]["submodel"]["api_calls"] == 1
    assert b"boundary" in requests[-1].content


def test_gap_and_legacy_cutoff_do_not_expand_authority(video, memory, tmp_path, sandbox):
    agent, _, _, replies = sandbox
    other = tmp_path / "b.mp4"
    shutil.copy(video, other)
    replies.extend(["detail", "summary"])
    clip = agent.load(
        [
            {"path": video, "start": "2026-01-01T00:00:00+00:00"},
            {"path": other, "start": "2026-01-01T00:00:06+00:00"},
        ]
    )
    replies.extend(
        [repl("print(see_batched([(4,6,'gap'),(3,7,'cross')]))"), "bridge", submit("both")]
    )
    result = clip.ask("What?")
    assert len(result.warnings) == 1
    assert [(r["timeline_start"], r["timeline_end"]) for r in result.references] == [(3, 4), (6, 7)]
    legacy = agent.load_memory(memory.memory_dir, query_time=2)
    replies.extend([repl("print(see_batched([(1,3,'late'),(1,2,'ok')]))"), "valid", submit("done")])
    result = legacy.ask("Before cutoff?")
    assert len(result.warnings) == 1 and result.usage["roles"]["submodel"]["api_calls"] == 1
    assert result.references[0]["end"] == 2 and legacy.frames(0, 4)[-1].time < 2


def test_tool_error_and_partial_warning_have_safe_details(video, tmp_path, sandbox):
    agent, _, requests, replies = sandbox
    agent.max_retries = 0
    replies.extend(
        [
            "detail",
            repl("print(see(0,1,'check'))"),
            httpx.Response(503, text="provider-private"),
            submit("unsure"),
        ]
    )
    clip = agent.load(video)
    with pytest.raises(PMMError) as failure:
        clip.ask("q")
    error = failure.value.to_dict()
    assert error["code"] == "tool_error" and error["role"] == "submodel"
    assert error["status"] == 503 and error["retryable"] is True
    assert error["details"][0]["tool"] == "see"
    assert b"503" in requests[-1].content and "provider-private" not in json.dumps(error)
    replies.extend(
        [
            repl("print(llm_query('check'))\nprint(see(0,1,'view'))"),
            httpx.Response(400, text="provider-private"),
            "visible",
            submit("partial"),
        ]
    )
    result = clip.ask("q")
    assert result.warnings == [
        {"tool": "llm_query", "role": "submodel", "code": "http", "status": 400, "retryable": False}
    ]
    assert "provider-private" not in json.dumps(result.to_dict())


def test_combined_question_preserves_group_and_local_clocks(video, tmp_path, sandbox):
    agent, _, requests, replies = sandbox
    second = tmp_path / "segment.mp4"
    shutil.copy(video, second)
    replies.extend(["Blue", "Two parts"])
    joined = agent.load([video, second], timeline="continuous")
    # The same physical file can also participate in a different timeline.
    other = agent.load(video)
    view = agent.combine(event=joined, baseline=other)
    assert view.usage["api_calls"] == 0 and len(requests) == 2
    step = repl(
        'print(see(3, 5, "cut", source="event"))\n'
        'print(see(0, 1, "other", source="baseline"))'
    )
    replies.extend([step, "At the cut", "Independently", submit("Two timelines.")])
    result = view.ask("Compare both groups.")
    assert b"timeline_id" in requests[2].content
    assert b"Omit source when" not in requests[2].content
    assert [r["timeline_id"] for r in result.references] == ["event", "event", "baseline"]
    assert [(r["start"], r["end"]) for r in result.references] == [(3, 4), (0, 1), (0, 1)]
    assert result.references[0]["source_id"] != result.references[2]["source_id"]
    assert not result.warnings and result.usage["roles"]["submodel"]["api_calls"] == 2
