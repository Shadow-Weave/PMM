import asyncio
import base64
from dataclasses import replace
import time

from pmm import Settings
from pmm.repl.local_repl import LocalREPL
from pmm.sandbox import open_session


def execute(code, question, memory, submodel):
    async def run():
        deadline = time.monotonic() + 15
        async with open_session(
            question, memory=memory, submodel=submodel, settings=Settings(),
            frame_cache=None, deadline=deadline,
        ) as session:
            return (await session.execute(code, deadline=deadline)).formatted_output

    return asyncio.run(run())


def test_see_request_text_then_pngs(video, question, memory, fake_service):
    question = replace(question, query_time=1.0)
    result = execute(
        'print(see(0.0, 2.5, "shape?"))', question, memory, fake_service.submodel
    )
    assert "[see DAY1 00:00:00-DAY1 00:00:01] Video interval 0.000-1.000 seconds. shape?" in result
    (path, body), = fake_service.requests
    assert path == "/v1/chat/completions"
    messages = body.pop("messages")
    assert type(body["temperature"]) is int and type(body["top_p"]) is int
    assert body == {
        "model": fake_service.submodel.model, "temperature": 0, "top_p": 1,
        "max_tokens": 2048, "repetition_penalty": 1.0, "top_k": -1,
    }
    (message,) = messages
    assert message["role"] == "user"
    text, *images = message["content"]
    assert text == {"type": "text", "text": "Video interval 0.000-1.000 seconds. shape?"}
    assert len(images) == 2
    for image in images:
        assert image["type"] == "image_url"
        prefix, encoded = image["image_url"]["url"].split(",", 1)
        assert prefix == "data:image/png;base64"
        assert base64.b64decode(encoded).startswith(b"\x89PNG\r\n\x1a\n")


def test_visual_batch_order_and_errors(video, question, memory, fake_service):
    question = replace(question, query_time=2.0)
    result = execute(
        'for item in see_batched([(0, 1, "first"), (2, 4, "late"), (1, 1.01, "brief"), (0, 1, "bad")]):\n'
        '    print(item)',
        question, memory, fake_service.submodel,
    )
    lines = [line for line in result.splitlines() if line.startswith("[see")]
    assert lines[:3] == [
        "[see DAY1 00:00:00-DAY1 00:00:01] Video interval 0.000-1.000 seconds. first",
        "[see error] ValueError: after query time",
        "[see error] ValueError: Zero frames in the requested interval",
    ]
    assert lines[3].startswith("[see error] BadRequestError: Error code: 400 - ")
    assert "synthetic failure" in lines[3]


def test_text_single_error_and_batched_slot_errors_keep_order(question, memory, fake_service):
    result = execute(
        'print(llm_query("bad"))\nfor item in llm_query_batched(["slow", "bad", "last"]):\n'
        '    print(item)',
        question, memory, fake_service.submodel,
    )
    lines = result.splitlines()[1:5]
    assert lines[1::2] == ["slow", "last"]
    assert lines[0].startswith("Error: Error code: 400 - ")
    assert lines[2].startswith("Error: llm() call failed - Error code: 400 - ")
    assert all("synthetic failure" in line for line in lines[0::2])
    assert len(fake_service.requests) == 4


def test_text_batch_communication_error(monkeypatch):
    def fail(*args, **kwargs):
        raise ConnectionError("synthetic control failure")

    monkeypatch.setattr("pmm.repl.local_repl.send_lm_request_batched", fail)
    with LocalREPL(lm_handler_address=("localhost", 9)) as repl:
        actual = repl._llm_query_batched(["one", "two"])
    assert actual == ["Error: LM query failed - synthetic control failure"] * 2
