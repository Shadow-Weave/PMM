"""Frozen visual tools and the OpenAI-compatible submodel client."""

import asyncio
import base64
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock
from urllib.parse import urlparse

from .memory_store import fmt_time
from .repl.base_lm import BaseLM
from .repl.types import ModelUsageSummary, UsageSummary

SEE_DESC = "see(t0: float, t1: float, question: str) -> str. Read video frames at absolute seconds; returns [see <start label>-<end label>] (labels follow the context time axis) followed by a visual answer, or [see error]. L0: Python over context is free. L2: llm_query costs one text-model call. L3: see costs one model call plus up to 64 images (about one L2 call plus image input). Start with cheaper operations before expensive ones; batch independent requests when possible. For final verification, pass the full original question and all options to see."
BATCH_DESC = "see_batched(requests: list[tuple[float, float, str]]) -> list[str]. Concurrent visual reads, at most 8 active calls, results in input order. Each item uses the same absolute-time semantics as see. L0 Python is free, L2 llm_query is one text call, L3 each see is one model call plus up to 64 images. Start cheap before expensive; batch independent requests when possible. Include the full original question and options when verifying an answer."


@dataclass(frozen=True)
class Submodel:
    url: str
    model: str = "Qwen/Qwen3-VL-8B-Instruct"
    # Match the frozen JSON number spellings in the default requests.
    temperature: float = 0
    top_p: float = 1
    max_tokens: int = 2048
    extra_body: dict = field(default_factory=lambda: {"repetition_penalty": 1.0, "top_k": -1})
    timeout_s: float = 300

    @property
    def endpoint(self) -> str:
        parsed = urlparse(self.url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Submodel must use a local endpoint")
        endpoint = self.url.rstrip("/")
        return endpoint + "/v1" if parsed.path.rstrip("/") == "" else endpoint


class SubmodelClient(BaseLM):
    def __init__(self, config: Submodel):
        import httpx
        from openai import OpenAI

        super().__init__(config.model, timeout=config.timeout_s)
        self.config = config
        self.endpoint = config.endpoint
        self.client = OpenAI(
            api_key="EMPTY",
            base_url=self.endpoint,
            max_retries=0,
            timeout=self.timeout,
            http_client=httpx.Client(trust_env=False),
        )
        self.last = ContextVar("pmm_last_submodel_usage", default=None)
        self.lock = Lock()
        self.totals = ModelUsageSummary(0, 0, 0)

    def arguments(self, prompt, model):
        if model is not None and model != self.model_name:
            raise ValueError("Only the configured local submodel is available")
        messages = [{"role": "user", "content": prompt}] if isinstance(prompt, str) else prompt
        return {
            "model": self.model_name,
            "messages": messages,
            "temperature": self.config.temperature,
            "top_p": self.config.top_p,
            "max_tokens": self.config.max_tokens,
            "extra_body": self.config.extra_body,
        }

    def record(self, response):
        usage = response.usage
        prompt_tokens = (usage.prompt_tokens or 0) if usage else 0
        completion_tokens = (usage.completion_tokens or 0) if usage else 0
        last = ModelUsageSummary(1, prompt_tokens, completion_tokens)
        self.last.set(last)
        with self.lock:
            self.totals = ModelUsageSummary(
                self.totals.total_calls + 1,
                self.totals.total_input_tokens + last.total_input_tokens,
                self.totals.total_output_tokens + last.total_output_tokens,
            )
        return response.choices[0].message.content or ""

    @staticmethod
    def request_failed(error):
        response = getattr(error, "response", None)
        status = getattr(response, "status_code", None)
        try:
            body = response.json()
            usage = body.get("usage", {})
        except (AttributeError, TypeError, ValueError):
            return
        if not isinstance(usage, dict):
            return
        counters = [usage.get("prompt_tokens"), usage.get("completion_tokens")]
        if all(type(value) is int and value >= 0 for value in counters):
            raw_message = f"Error code: {status} - {body}"
            if getattr(error, "message", None) == raw_message:
                visible = {key: value for key, value in body.items() if key != "usage"}
                error.message = f"Error code: {status} - {visible}"
                error.args = (error.message,)

    def completion(self, prompt, model=None):
        arguments = self.arguments(prompt, model)
        try:
            response = self.client.chat.completions.create(**arguments)
        except Exception as exc:
            self.request_failed(exc)
            raise
        return self.record(response)

    async def acompletion(self, prompt, model=None):
        import httpx
        from openai import AsyncOpenAI

        arguments = self.arguments(prompt, model)
        # The REPL can call a batch on a different event loop each time.
        async with AsyncOpenAI(
            api_key="EMPTY",
            base_url=self.endpoint,
            max_retries=0,
            timeout=self.timeout,
            http_client=httpx.AsyncClient(trust_env=False),
        ) as client:
            try:
                response = await client.chat.completions.create(**arguments)
            except Exception as exc:
                self.request_failed(exc)
                raise
            return self.record(response)

    def get_usage_summary(self):
        with self.lock:
            return UsageSummary({self.model_name: self.totals})

    def get_last_usage(self):
        return self.last.get() or ModelUsageSummary(0, 0, 0)

    def close(self):
        self.client.close()


def visual_tools(clips, query_time, frame_store, submodel):
    def prepare(t0, t1, question):
        if query_time is not None:
            t1 = min(t1, query_time)
        if query_time is not None and t0 >= t1:
            raise ValueError("after query time")
        batch = frame_store.frames(clips, t0, t1)
        if not batch.pngs:
            raise ValueError("Zero frames in the requested interval")
        content = [
            {"type": "text", "text": f"Video interval {t0:.3f}-{t1:.3f} seconds. {question}"}
        ]
        content.extend(
            {
                "type": "image_url",
                "image_url": {"url": "data:image/png;base64," + base64.b64encode(value).decode()},
            }
            for value in batch.pngs
        )
        return t1, [{"role": "user", "content": content}]

    def see(t0, t1, question):
        try:
            t1, prompt = prepare(t0, t1, question)
            response = submodel.completion(prompt)
            return f"[see {fmt_time(t0)}-{fmt_time(t1)}] {response}"
        except Exception as exc:
            return f"[see error] {type(exc).__name__}: {exc}"

    async def asee(t0, t1, question):
        try:
            t1, prompt = await asyncio.to_thread(prepare, t0, t1, question)
            response = await submodel.acompletion(prompt)
            return f"[see {fmt_time(t0)}-{fmt_time(t1)}] {response}"
        except Exception as exc:
            return f"[see error] {type(exc).__name__}: {exc}"

    def see_batched(requests):
        async def batch():
            semaphore = asyncio.Semaphore(8)

            async def one(request):
                async with semaphore:
                    return await asee(*request)

            return await asyncio.gather(*(one(request) for request in requests))

        return asyncio.run(batch())

    return {
        "see": {"tool": see, "description": SEE_DESC},
        "see_batched": {"tool": see_batched, "description": BATCH_DESC},
    }
