"""OpenAI-compatible caption and summary requests."""

import base64
import time
from urllib.parse import urlparse

import httpx


WRITER_MODEL = "Qwen/Qwen3.8-27B"
TEMPERATURE = 0
CAPTION_MAX_TOKENS = 512
SUMMARY_MAX_TOKENS = 1024


class Writer:
    def __init__(self, url, model):
        parsed = urlparse(url)
        if parsed.scheme != "http" or parsed.hostname not in {"127.0.0.1", "localhost", "::1"}:
            raise ValueError("Memory writer must use a local endpoint")
        self.url, self.model = url.rstrip("/"), model
        if not self.url.endswith("/v1"):
            self.url += "/v1"
        self.client = httpx.Client(trust_env=False, timeout=600)

    def close(self):
        self.client.close()

    def _request(self, prompt, content, limit):
        for attempt, delay in enumerate((0, 5, 20, 60)):
            if delay:
                time.sleep(delay)
            try:
                response = self.client.post(
                    self.url + "/chat/completions",
                    json={
                        "model": self.model, "temperature": TEMPERATURE, "max_tokens": limit,
                        "chat_template_kwargs": {"enable_thinking": False},
                        "messages": [
                            {"role": "system", "content": prompt},
                            {"role": "user", "content": content},
                        ],
                    },
                )
            except httpx.HTTPError as exc:
                if attempt == 3:
                    raise RuntimeError(f"Writer transport failed: {type(exc).__name__}") from None
                continue
            if response.status_code != 200:
                if "out of memory" in response.text.casefold() or attempt == 3:
                    raise RuntimeError(f"Writer HTTP status {response.status_code}")
                continue
            try:
                text = response.json()["choices"][0]["message"]["content"]
                if not isinstance(text, str) or not text.strip():
                    raise ValueError
            except (ValueError, KeyError, TypeError, IndexError):
                if attempt == 3:
                    raise ValueError("Writer returned invalid text") from None
                continue
            return text.strip()

    def caption(self, frames, lines, prompt):
        content = [
            {"type": "image_url", "image_url": {
                "url": "data:image/png;base64," + base64.b64encode(frame).decode("ascii")
            }}
            for frame in frames
        ]
        if lines:
            content.append({
                "type": "text",
                "text": "Transcript:\n" + "\n".join(f"[{r.t0:g}-{r.t1:g}] {r.text}" for r in lines),
            })
        return self._request(prompt, content, CAPTION_MAX_TOKENS)

    def summarize(self, children, prompt):
        content = "\n".join(f"[{r.t0:g}-{r.t1:g}] {r.text}" for r in children)
        return self._request(prompt, content, SUMMARY_MAX_TOKENS)
