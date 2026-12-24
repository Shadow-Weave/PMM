"""Reader request caps with real Python execution and scripted HTTP responses."""

import asyncio
import json
from types import SimpleNamespace

import httpx
import pytest

from pmm_video import PMM, Limits, PMMError, reader


def _block(code):
    fence = chr(96) * 3
    return f"{fence}repl\n{code}\n{fence}"


_DONE = _block('answer["content"] = "done"\nanswer["ready"] = True')


def _ask(monkeypatch, cap, *replies, total_tokens=262144, video=None):
    requests = []
    responses = iter(replies)

    async def send(self, request, **kwargs):
        requests.append(json.loads(request.content)["messages"])
        reply = next(responses)
        await asyncio.sleep(0)  # Let concurrent requests reach admission before settlement.
        if isinstance(reply, int):
            return httpx.Response(reply, request=request)
        choice = {"message": {"content": reply}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 100, "completion_tokens": 50}
        return httpx.Response(200, request=request, json={"choices": [choice], "usage": usage})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    agent = PMM(
        api_key="fixture", max_requests=cap, notice=lambda _: None,
        limits=Limits(total_tokens=total_tokens),
    )
    if video is None:
        video = SimpleNamespace(context={"video": {"timeline": "continuous"}, "sources": []})
    with agent._operations() as ops:
        result = asyncio.run(reader.run(video, ops, "What happened?", False))
        assert result.answer == "done" and not result.warnings
        assert result.usage["api_calls"] == len(requests)
    return requests


@pytest.mark.parametrize("cap", [None, 1, 7])
def test_remaining_and_visual_guidance(monkeypatch, cap):
    (messages,) = _ask(monkeypatch, cap, _DONE)
    instructions, prompt = messages[0]["content"], messages[-1]["content"]
    assert "precisely timestamped frames" in instructions and "contiguous" in instructions
    assert "off-screen" in instructions and "Stop reviewing" in instructions
    assert ("Requests left:" in prompt) == (cap is not None)
    if cap is not None:
        assert f"Requests left: {cap} " in prompt
    assert ("Submit now" in prompt) == (cap == 1)


def test_no_tool_dispatch_or_fatal_when_only_final_request_remains(monkeypatch):
    code = "print(see(0, 1, 'details'), llm_query('describe'))"
    first, last = _ask(monkeypatch, 2, _block(code), _DONE)
    assert "Requests left: 2 " in first[-1]["content"]
    feedback = last[-1]["content"]
    assert feedback.count(reader._RESERVED) == 2
    assert "Requests left: 1 " in feedback and "No more tools" in feedback


def test_keep_earlier_batch_observations_for_submission(monkeypatch):
    code = "print(llm_query_batched(['a','b','c','d','e']))"
    *_, last = _ask(monkeypatch, 4, _block(code), "first fact", "next fact", _DONE)
    feedback = last[-1]["content"]
    assert feedback.count(reader._RESERVED) == 3
    assert "first fact" in feedback and "next fact" in feedback
    assert "Requests left: 1 " in feedback


def test_retry_cannot_take_the_submission_slot(monkeypatch):
    code = "print(llm_query('first'), llm_query('second'))"
    *_, last = _ask(monkeypatch, 4, _block(code), "observed", 429, _DONE)
    feedback = last[-1]["content"]
    assert reader._RESERVED in feedback and "observed" in feedback
    assert "Requests left: 1 " in feedback


@pytest.mark.parametrize("cap,size", [(100, 30000), (None, 12000)])
def test_tool_must_leave_tokens_for_final_answer(monkeypatch, cap, size):
    # The second tool either exceeds the remaining budget or fits only by
    # consuming the next Root turn. Later, smaller calls must also stop.
    code = f"print(llm_query('a'), llm_query('x'*{size}), llm_query('b'))"
    _, _, last = _ask(monkeypatch, cap, _block(code), "first fact", _DONE, total_tokens=18000)
    feedback = last[-1]["content"]
    assert "first fact" in feedback and feedback.count(reader._RESERVED) == 2
    assert "No more tools" in feedback


def test_concurrent_tools_share_one_token_allowance(monkeypatch):
    # Either lookup fits alone. Only one fits while the other is in flight.
    code = "print(llm_query_batched(['a', 'b']))"
    _, _, last = _ask(monkeypatch, None, _block(code), "fact", _DONE, total_tokens=10500)
    feedback = last[-1]["content"]
    assert "fact" in feedback and feedback.count(reader._RESERVED) == 1


def test_visual_batch_preserves_a_successful_lookup(monkeypatch):
    from pmm_video.media import Frame

    def frames(start, end, **kwargs):
        return [Frame(b"png", "a", "a.mp4", start, start, start, end)] * (1 if not start else 32)

    video = SimpleNamespace(
        context={"video": {"timeline": "continuous"}, "sources": []},
        _interval=lambda *args: [True],
        _lookup_bounds=lambda source: (0, 10),
        frames=frames,
    )
    code = "print(see_batched([(0,1,'first'), (1,9,'details')]))"
    _, _, last = _ask(
        monkeypatch, 100, _block(code), "orange", _DONE, total_tokens=18000, video=video
    )
    feedback = last[-1]["content"]
    assert "orange" in feedback and reader._RESERVED in feedback


def test_real_tool_overrun_still_fails(monkeypatch):
    async def send(self, request, **kwargs):
        tool = len(json.loads(request.content)["messages"]) == 2
        text = "fact" if tool else _block("print(llm_query('check'))")
        choice = {"message": {"content": text}, "finish_reason": "stop"}
        usage = {"prompt_tokens": 18000 if tool else 100, "completion_tokens": 50}
        return httpx.Response(200, request=request, json={"choices": [choice], "usage": usage})

    monkeypatch.setattr(httpx.AsyncClient, "send", send)
    agent = PMM(api_key="fixture", limits=Limits(total_tokens=18000), notice=lambda _: None)
    video = SimpleNamespace(context={"video": {"timeline": "continuous"}, "sources": []})
    with pytest.raises(PMMError) as exc, agent._operations() as ops:
        asyncio.run(reader.run(video, ops, "Check", False))
    assert exc.value.code == "token_limit" and exc.value.role == "submodel"
    assert exc.value.usage["api_calls"] == 2
