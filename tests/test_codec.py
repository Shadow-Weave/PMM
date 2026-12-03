import asyncio
import os
import time
from pathlib import Path

import pytest

from pmm import prompts
from pmm.root import BudgetExceeded, Codec, SGLangRoot, TokenLedger


@pytest.fixture(scope="module")
def model_path():
    setting = os.environ.get("PMM_TEST_TOKENIZER")
    if not setting or not (Path(setting) / "tokenizer.json").is_file():
        pytest.skip("Set PMM_TEST_TOKENIZER to a local Qwen3.5 tokenizer")
    return setting


@pytest.fixture(scope="module")
def codec(model_path):
    return Codec(SGLangRoot("http://localhost", model_path).tokenizer)


def test_prompt_chunks_match_full_chat_render(codec):
    messages = [{"role": "system", "content": "System."}, {"role": "user", "content": "Prompt."}]
    expected = codec.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False,
        enable_thinking=False,
    )
    ledger = TokenLedger(codec)
    for message in messages:
        ledger.message(message)
    ledger.begin_generation()
    assert ledger.ids == expected
    assert codec.tokenizer.decode(codec.prefix).endswith("<think>\n\n</think>\n\n")


def test_cut_keeps_token_containing_closure_and_following_char(codec):
    fence = chr(96) * 3
    source = f"{fence}repl\nprint(1)\n{fence}.\n{fence}repl\nprint(2)\n{fence}"
    tokens = codec.tokenizer.encode(source, add_special_tokens=False)
    raw, text, code, dropped, kept, ending = TokenLedger(codec).reply(tokens)
    assert raw == source and code == "print(1)" and dropped == 1
    assert text == f"{fence}repl\nprint(1)\n{fence}."
    assert tokens[:len(kept)] == kept
    prev = codec.tokenizer.decode(kept[:-1], skip_special_tokens=False)
    assert prompts.first_block(prev)[3] is None
    assert ending == codec.ending


def test_ending_tail_only_when_retained_ids_end_with_end_token(codec):
    body = codec.tokenizer.encode("A", add_special_tokens=False)
    ledger = TokenLedger(codec)
    assert ledger.reply(body)[-1] == codec.ending
    reply = ledger.reply(body + [codec.end_id], forced=True)
    assert reply[1] == "A"
    assert reply[-1] == codec.ending_tail
    assert codec.tokenizer.decode(codec.ending_tail) == "\n"


def test_ledger_budget_caps_generation_and_charges_ending(codec):
    ledger = TokenLedger(codec)
    ledger.message({"role": "user", "content": "Budget."})
    ledger.begin_generation()
    reserved = 17
    budget = ledger.length + len(ledger.ending) + reserved + 3
    assert ledger.remaining(40, budget, reserved, 1) == 3
    assert ledger.remaining(2, budget, reserved, 1) == 2
    ledger.require(3, ledger.length + 3, 1, "response")
    with pytest.raises(BudgetExceeded) as exc:
        ledger.require(4, ledger.length + 3, 1, "response")
    assert exc.value.detail["phase"] == "response"
    with pytest.raises(BudgetExceeded):
        ledger.remaining(40, budget - 3, reserved, 1)


def test_sglang_request_and_response(model_path, fake_service):
    root = SGLangRoot(fake_service.url, model_path)
    meta = {"finish_reason": {"type": "stop"}, "completion_tokens": 2,
            "output_token_logprobs": [[-0.5, 11, "ignored"], [0.0, 12, "ignored"]]}
    fake_service.root_replies.append((200, {"text": "ignored", "meta_info": meta}, 0))
    assert asyncio.run(root.generate([1, 2], 3, time.monotonic() + 5)) == [11, 12]
    (path, body), = fake_service.requests
    assert path == "/generate"
    assert body.pop("rid")
    assert body == {
        "input_ids": [1, 2], "return_logprob": True,
        "sampling_params": {"temperature": 0, "top_p": 1, "top_k": -1, "max_new_tokens": 3},
    }


@pytest.mark.parametrize(
    "meta,exception",
    [
        ({"finish_reason": "abort", "output_token_logprobs": [[0, 1]]}, RuntimeError),
        ({"output_token_logprobs": []}, ValueError),
        ({"output_token_logprobs": [[0, 1], [0, 2]]}, ValueError),
        ({"completion_tokens": 2, "output_token_logprobs": [[0, 1]]}, ValueError),
        ({"output_token_logprobs": [[float("inf"), 1]]}, ValueError),
    ],
)
def test_sglang_rejects_invalid_tokens(model_path, fake_service, meta, exception):
    root = SGLangRoot(fake_service.url, model_path)
    fake_service.root_replies.append((200, {"meta_info": meta}, 0))
    with pytest.raises(exception):
        asyncio.run(root.generate([1], 1, time.monotonic() + 5))


@pytest.mark.parametrize("cancel", [False, True])
def test_sglang_abort_is_scoped_to_owned_rid(model_path, fake_service, cancel):
    root = SGLangRoot(fake_service.url, model_path)
    fake_service.root_replies.append((200, {}, 0.8))

    async def run():
        deadline = time.monotonic() + (5 if cancel else 0.25)
        task = asyncio.create_task(root.generate([1], 1, deadline))
        if cancel:
            async with asyncio.timeout(3):
                while not fake_service.requests:
                    await asyncio.sleep(0.005)
            task.cancel()
            task.cancel()
        with pytest.raises(asyncio.CancelledError if cancel else TimeoutError):
            await task

    asyncio.run(run())
    generate, abort = fake_service.requests
    assert generate[0] == "/generate" and abort == ("/abort_request", {"rid": generate[1]["rid"]})
