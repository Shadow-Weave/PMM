"""SGLang token generation and append-only Qwen3.5 framing."""

import asyncio
import math
import time
from typing import TYPE_CHECKING, Protocol
from uuid import uuid4

from .prompts import first_block

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizer


class Root(Protocol):
    tokenizer: "PreTrainedTokenizer"

    async def generate(self, input_ids: list[int], max_new_tokens: int, deadline: float) -> list[int]: ...


class SGLangRoot:
    def __init__(self, url: str, model_path: str):
        from transformers import AutoTokenizer

        self.url = url.rstrip("/")
        self.model_path = str(model_path)
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path, local_files_only=True, token=False
        )

    async def generate(self, input_ids: list[int], max_new_tokens: int, deadline: float) -> list[int]:
        import httpx

        rid = uuid4().hex
        payload = {
            "rid": rid,
            "input_ids": input_ids,
            "return_logprob": True,
            "sampling_params": {
                "temperature": 0,
                "top_p": 1,
                "top_k": -1,
                "max_new_tokens": max_new_tokens,
            },
        }
        async with httpx.AsyncClient(trust_env=False) as client:
            try:
                async with asyncio.timeout_at(deadline):
                    response = await client.post(
                        self.url + "/generate", json=payload,
                        timeout=max(0.001, deadline - time.monotonic()),
                    )
            except (asyncio.CancelledError, TimeoutError, httpx.TimeoutException) as exc:
                async def abort():
                    async with asyncio.timeout(5):
                        result = await client.post(
                            self.url + "/abort_request", json={"rid": rid}, timeout=5
                        )
                        result.raise_for_status()

                task = asyncio.create_task(abort())
                cancelled = isinstance(exc, asyncio.CancelledError)
                while not task.done():
                    try:
                        await asyncio.shield(task)
                    except asyncio.CancelledError:
                        cancelled = True
                    except (httpx.HTTPError, TimeoutError):
                        break
                try:
                    task.result()
                except (httpx.HTTPError, TimeoutError):
                    pass
                if cancelled:
                    raise asyncio.CancelledError from None
                raise
            response.raise_for_status()
            meta = response.json()["meta_info"]
        finish = meta.get("finish_reason", {})
        finish = finish.get("type") if isinstance(finish, dict) else finish
        if finish == "abort":
            raise RuntimeError("SGLang generation aborted")
        rows = meta["output_token_logprobs"]
        if not isinstance(rows, list) or not rows or len(rows) > max_new_tokens:
            raise ValueError("Invalid SGLang response length")
        if len(rows) != meta.get("completion_tokens", len(rows)):
            raise ValueError("SGLang token count and logprobs differ")
        if any(
            not isinstance(row, (list, tuple))
            or len(row) < 2
            or not isinstance(row[0], (int, float))
            or not math.isfinite(row[0])
            or type(row[1]) is not int
            or row[1] < 0
            for row in rows
        ):
            raise ValueError("Invalid Root token/logprob alignment")
        return [row[1] for row in rows]


class BudgetExceeded(Exception):
    def __init__(self, turn, length, needed, phase):
        self.detail = {"turn": turn, "length": length, "needed": needed, "phase": phase}
        super().__init__("Question token budget exhausted")


class Codec:
    """Render one message at a time with the Qwen3.5 chat template."""

    end_token = "<|im_end|>"

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.placeholder = {"role": "user", "content": "FOR CALCULATING LOSS MASK ONLY"}
        self.placeholder_ids = self._render([self.placeholder])
        self.message_ids({"role": "system", "content": "Synthetic codec boundary check"})
        self.ending_tail = tokenizer.encode("\n", add_special_tokens=False)
        self.ending = tokenizer.encode(self.end_token + "\n", add_special_tokens=False)
        self.end_id = tokenizer.convert_tokens_to_ids(self.end_token)
        example = {"role": "user", "content": ""}
        base = self.message_ids(example)
        prefixed = self._render([example], add_generation_prompt=True)
        if prefixed[: len(base)] != base or len(prefixed) == len(base):
            raise ValueError("Invalid generation prefix")
        self.prefix = prefixed[len(base) :]
        if "<think>\n\n</think>\n\n" not in tokenizer.decode(self.prefix, skip_special_tokens=False):
            raise ValueError("Configured generation prefix missing")

    def message_ids(self, message):
        if message["role"] == "system":
            ids = self._render([message, self.placeholder])
            if (
                not self.placeholder_ids
                or ids[-len(self.placeholder_ids) :] != self.placeholder_ids
            ):
                raise ValueError("Placeholder user is not an exact system-render suffix")
            return ids[: -len(self.placeholder_ids)]
        ids = self._render([self.placeholder, message])
        if ids[: len(self.placeholder_ids)] != self.placeholder_ids:
            raise ValueError("Placeholder user is not an exact message-render prefix")
        return ids[len(self.placeholder_ids) :]

    def _render(self, messages, *, add_generation_prompt=False):
        return list(
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=add_generation_prompt,
                return_dict=False,
                enable_thinking=False,
            )
        )


class TokenLedger:
    def __init__(self, codec):
        self.codec = codec
        self.tokenizer = codec.tokenizer
        self.ids: list[int] = []
        self.prefix, self.ending, self.end_id = codec.prefix, codec.ending, codec.end_id

    @property
    def length(self):
        return len(self.ids)

    def message_ids(self, message):
        return self.codec.message_ids(message)

    def message(self, message):
        self.ids.extend(self.message_ids(message))

    def begin_generation(self):
        self.ids.extend(self.prefix)

    def reserve(self, forced_message, max_new_tokens):
        return (
            len(self.message_ids(forced_message))
            + len(self.prefix)
            + max_new_tokens
            + len(self.ending)
        )

    def require(self, needed, budget, turn, phase):
        if self.length + needed > budget:
            raise BudgetExceeded(turn, self.length, needed, phase)

    def remaining(self, maximum, budget, reserve, turn):
        available = budget - self.length - len(self.ending) - reserve
        if available < 1:
            raise BudgetExceeded(turn, self.length, len(self.ending) + reserve + 1, "generation")
        return min(maximum, available)

    def reply(self, response_ids, *, forced=False):
        if not response_ids:
            raise ValueError("Missing Root tokens")
        raw = self.tokenizer.decode(response_ids, skip_special_tokens=False)
        _, code, dropped, close = (raw, None, 0, None) if forced else first_block(raw)
        keep = len(response_ids)
        if close is not None:
            low, high = 1, keep
            while low < high:
                middle = (low + high) // 2
                prefix = self.tokenizer.decode(response_ids[:middle], skip_special_tokens=False)
                if first_block(prefix)[3] is not None:
                    high = middle
                else:
                    low = middle + 1
            keep = low
        ids = response_ids[:keep]
        text = self.tokenizer.decode(ids, skip_special_tokens=False)
        ends_generation = ids[-1] == self.end_id
        if ends_generation:
            text = text.removesuffix(self.codec.end_token)
        suffix = self.codec.ending_tail if ends_generation else self.ending
        return raw, text, code, dropped, ids, suffix
