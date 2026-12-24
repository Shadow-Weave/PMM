"""Local and mixed SDK roles, with a real offline tokenizer and scripted HTTP."""

import json
import os
from collections import deque
from pathlib import Path

import httpx
import pytest
from pmm_video import PMM, Limits, Model, PMMError
from pmm_video._qwen import load_tokenizer

_GENERATE = "http://127.0.0.1:31001"
_LOCAL = "http://127.0.0.1:31002/v1"
_REMOTE = "https://chat.invalid/v1"


def block(code, language="repl"):
    return f"```{language}\n{code}\n```"


def submit(text):
    return block(f"answer['content']={text!r}\nanswer['ready']=True")


@pytest.fixture(scope="module")
def native():
    pytest.importorskip("transformers")
    path = os.environ.get("PMM_TEST_TOKENIZER")
    if not path or not (Path(path) / "tokenizer.json").is_file():
        pytest.skip("Set PMM_TEST_TOKENIZER to a local Qwen3.5 tokenizer")
    return Model.sglang(_GENERATE, path), load_tokenizer(path)


def _tokens(tokenizer, text, input_count=3, reason="stop"):
    ids = tokenizer.encode(text, add_special_tokens=False)
    return {
        "text": "ignore the server's decoded string",
        "meta_info": {
            "finish_reason": {"type": reason},
            "completion_tokens": len(ids),
            "prompt_tokens": input_count,
            "output_token_logprobs": [[-0.5, token, ""] for token in ids],
        },
    }


@pytest.fixture
def scripted(monkeypatch):
    calls = []
    replies = deque()

    def respond(request):
        calls.append(request)
        response = replies.popleft()
        if isinstance(response, httpx.Response):
            return response
        if isinstance(response, str):
            response = {"choices": [{"message": {"content": response}, "finish_reason": "stop"}]}
        return httpx.Response(200, json=response)

    client, async_client = httpx.Client, httpx.AsyncClient
    transport = httpx.MockTransport(respond)
    monkeypatch.setattr(httpx, "Client", lambda **kw: client(transport=transport, **kw))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: async_client(transport=transport, **kw))
    return calls, replies


def test_native_round_trips_real_token_ids_with_mixed_tools(video, memory, native, scripted):
    cfg, tokenizer = native
    calls, replies = scripted
    question = "What happened when the bell rang?"
    first = block(
        "import re\nhits=[r for r in context['asr'] if re.search('bell',r['text'])]\nprint(len(hits))"
    )
    second = block("evidence=see(0,2,hits[0]['text'])\nprint(evidence)", "python")
    last = block("answer['content']=evidence\nanswer['ready']=True")
    replies.extend(
        [
            _tokens(tokenizer, first),
            _tokens(tokenizer, second),
            "The square moved.",
            _tokens(tokenizer, last),
        ]
    )
    agent = PMM(
        root=cfg,
        submodel=Model.compatible(_REMOTE, "reader", api_key="fixture-only", vision=True),
    )
    result = agent.load_memory(memory.memory_dir, video_id="synthetic").ask(question)
    assert result.answer == "The square moved." and result.turns == 3
    assert result.references[0]["sample_times"] == [0, 1]
    assert [str(r.url) for r in calls] == [
        _GENERATE + "/generate",
        _GENERATE + "/generate",
        _REMOTE + "/chat/completions",
        _GENERATE + "/generate",
    ]
    assert calls[2].headers["authorization"] == "Bearer fixture-only"
    assert calls[2].content.count(b"data:image/png;base64") == 2
    root_requests = [calls[0], calls[1], calls[3]]
    assert all("authorization" not in r.headers for r in root_requests)
    sequences = []
    for req in root_requests:
        payload = json.loads(req.content)
        assert payload["return_logprob"] is True
        assert payload["sampling_params"]["max_new_tokens"] == agent.limits.generation_tokens
        ids = payload["input_ids"]
        assert ids and all(type(i) is int for i in ids)
        sequences.append(ids)
    prompts = [tokenizer.decode(ids, skip_special_tokens=False) for ids in sequences]
    assert question in prompts[0] and "A bell rings." not in prompts[0]
    assert "<think>\n\n</think>" in prompts[0]
    assert not any(
        word in prompts[0].lower()
        for word in (
            "option letter",
            "multiple choice",
            "best guess",
            "reply with only one letter",
        )
    )
    assert "REPL output:" in prompts[1] and "hits" in prompts[1]
    assert "The square moved." in prompts[2]
    for previous, reply, current in zip(
        sequences[:-1], (first, second), sequences[1:], strict=True
    ):
        prefix = previous + tokenizer.encode(reply, add_special_tokens=False)
        assert current[: len(prefix)] == prefix
    root = result.usage["roles"]["root"]
    assert root["api_calls"] == 3 and root["input_tokens"] == 9
    assert root["output_tokens"] == sum(
        len(tokenizer.encode(text, add_special_tokens=False)) for text in (first, second, last)
    )
    assert result.usage["roles"]["submodel"]["images"] == 2


@pytest.mark.parametrize("include_end", [True, False])
def test_native_turn_has_one_end_marker(memory, native, scripted, include_end):
    cfg, tokenizer = native
    calls, replies = scripted
    first = block("n=2\nprint(n)")
    marker = "<|im_end|>" if include_end else ""
    replies.extend(
        [_tokens(tokenizer, first + marker), _tokens(tokenizer, submit("two") + marker)]
    )
    result = PMM(root=cfg).load_memory(memory.memory_dir).ask("How many?")
    assert result.answer == "two" and result.turns == 2
    assert result.usage["api_calls"] == 2 and not result.warnings
    start, following = [json.loads(r.content)["input_ids"] for r in calls]
    body = tokenizer.encode(first, add_special_tokens=False)
    assert following[: len(start) + len(body)] == start + body
    after = tokenizer.decode(following[len(start) + len(body) :], skip_special_tokens=False)
    assert after.startswith("<|im_end|>\n<|im_start|>user\n")


@pytest.mark.parametrize(
    ("limits", "reason"),
    [
        (Limits(context_tokens=64, generation_tokens=16), "context_limit"),
        (Limits(total_tokens=8), "token_limit"),
    ],
)
def test_native_reserves_room_before_sending(memory, native, scripted, limits, reason):
    cfg, _ = native
    clip = PMM(root=cfg, limits=limits).load_memory(memory.memory_dir)
    with pytest.raises(PMMError) as exc:
        clip.ask("How many?")
    assert exc.value.code == reason
    assert exc.value.usage["api_calls"] == 0 and not scripted[0]


@pytest.mark.parametrize(("finish", "reason"), [("length", "output_limit"), ("abort", "protocol")])
def test_native_no_submission_from_partial_generation(memory, native, scripted, finish, reason):
    cfg, tokenizer = native
    calls, replies = scripted
    replies.append(_tokens(tokenizer, submit("unusable"), reason=finish))
    clip = PMM(root=cfg).load_memory(memory.memory_dir)
    with pytest.raises(PMMError) as exc:
        clip.ask("What happened?")
    assert exc.value.code == reason and exc.value.role == "root"
    assert len(calls) == exc.value.usage["api_calls"] == 1


def test_native_tool_failure_is_not_an_answer(memory, native, scripted, capsys):
    cfg, tokenizer = native
    calls, replies = scripted
    code = block("print(llm_query('check'))\nanswer['content']='unknown'\nanswer['ready']=True")
    replies.extend([_tokens(tokenizer, code), httpx.Response(400, text="private-service-body")])
    clip = PMM(root=cfg, submodel=Model.local(_LOCAL, "submodel")).load_memory(memory.memory_dir)
    with pytest.raises(PMMError) as exc:
        clip.ask("Why?", verbose=True)
    assert exc.value.code == "tool_error" and len(calls) == 2
    assert "private-service-body" not in str(exc.value) + repr(capsys.readouterr())
    assert exc.value.usage["roles"]["submodel"]["failed"] == 1


def test_compatible_chat_root_and_local_writer_keep_separate_credentials(video, scripted, tmp_path):
    calls, replies = scripted
    replies.extend(
        [
            "A square.",
            block("label=llm_query('name shape')\nprint(label)"),
            "Square",
            submit("A square."),
        ]
    )
    local = Model.local(_LOCAL, "vl", vision=True)
    agent = PMM(
        root=Model.compatible(_REMOTE, "remote", api_key="root-only"),
        writer=local,
        submodel=local,
        cache_dir=tmp_path / "cache",
        api_key="unused-default",
    )
    result = agent.load(video, asr=False).ask("What is this?")
    assert result.answer == "A square." and result.turns == 2
    assert [r.url.host for r in calls] == [
        "127.0.0.1",
        "chat.invalid",
        "127.0.0.1",
        "chat.invalid",
    ]
    for i, request in enumerate(calls):
        data = json.loads(request.content)
        if i % 2:
            assert (
                request.headers["authorization"] == "Bearer root-only" and data["model"] == "remote"
            )
            assert b"data:image" not in request.content
        else:
            assert "authorization" not in request.headers and data["model"] == "vl"
            assert data["chat_template_kwargs"]["enable_thinking"] is False
    assert b"Square" in calls[-1].content and b"data:image/png" in calls[0].content


@pytest.mark.parametrize("first_language", ["repl", "python"])
def test_native_uses_open_answer_fence_rules(memory, native, scripted, first_language):
    cfg, tokenizer = native
    calls, replies = scripted
    first = block("n=3\nprint(n)", first_language) + "\n" + submit("ignored")
    replies.extend(
        [
            _tokens(tokenizer, first),
            _tokens(tokenizer, block("answer['content']=str(n)\nanswer['ready']=True")),
        ]
    )
    result = PMM(root=cfg).load_memory(memory.memory_dir).ask("Count")
    assert result.answer == "3" and result.turns == 2
    second = json.loads(calls[1].content)
    assert "Ignored 1" in tokenizer.decode(second["input_ids"])


@pytest.mark.parametrize("cap", [1, 2])
def test_native_cancellation_uses_own_request_id_within_budget(monkeypatch, memory, native, cap):
    import asyncio

    cfg, _ = native
    started = asyncio.Event()
    ended = asyncio.Event()
    calls = []

    async def send(request):
        calls.append(request)
        if request.url.path == "/abort_request":
            return httpx.Response(200, json={})
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            ended.set()

    def reject_sync(request):
        pytest.fail("native question used a blocking transport")

    client, async_client = httpx.Client, httpx.AsyncClient
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(reject_sync), **kw)
    )
    monkeypatch.setattr(
        httpx, "AsyncClient", lambda **kw: async_client(transport=httpx.MockTransport(send), **kw)
    )

    async def run():
        clip = PMM(root=cfg, max_requests=cap).load_memory(memory.memory_dir)
        task = asyncio.create_task(clip.aask("Count"))
        await asyncio.wait_for(started.wait(), timeout=5)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert ended.is_set()
        assert len(calls) == clip.last_usage["api_calls"] == cap
        assert clip.last_usage["failed"] == 1
        rid = json.loads(calls[0].content)["rid"]
        if cap == 2:
            assert calls[1].url.path == "/abort_request"
            assert json.loads(calls[1].content) == {"rid": rid}

    asyncio.run(run())
