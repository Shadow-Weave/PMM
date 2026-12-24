"""Endpoint selection is a host decision. No model may supply a URL or a key."""

import hashlib
import json
import math
import os
import sys
from dataclasses import dataclass, field, replace
from urllib.parse import urlsplit

RETRYABLE_STATUS = frozenset({408, 429, 500, 502, 503, 504})


class PMMError(RuntimeError):
    """A safe diagnostic, suitable for a CLI or a tool observation."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        role=None,
        status=None,
        retryable=None,
        details=None,
    ):
        super().__init__(message)
        self.code, self.role, self.status = code, role, status
        self.retryable = (
            code in ("timeout", "transport") or status in RETRYABLE_STATUS
            if retryable is None
            else retryable
        )
        self.details = details
        self.usage = None

    def to_dict(self):
        result = {
            "code": self.code,
            "message": str(self),
            "role": self.role,
            "status": self.status,
            "retryable": self.retryable,
            "usage": self.usage,
        }
        if self.details is not None:
            result["details"] = self.details
        return result


def positive(name, value, *, integer=False, allow_zero=False):
    types = (int,) if integer else (int, float)
    if (
        type(value) not in types
        or value < 0
        or value > sys.maxsize
        or not math.isfinite(value)
        or (not value and not allow_zero)
    ):
        raise ValueError(f"Invalid {name}.")


@dataclass(frozen=True)
class Limits:
    """Resource and execution limits for the PMM Video reader."""

    turns: int = 20
    context_tokens: int = 65536
    generation_tokens: int = 4096
    total_tokens: int = 262144
    observation_chars: int = 20000
    startup_s: float = 45
    execution_s: float = 15
    question_s: float = 600
    memory_bytes: int = 536870912
    batch_size: int = 32

    def __post_init__(self):
        for key, value in vars(self).items():
            positive(key, value, integer=not key.endswith("_s"))
        if self.generation_tokens >= self.context_tokens:
            raise ValueError("Reserve room for input in the context window.")
        if self.observation_chars > 1024**2:
            raise ValueError("Use at most 1048576 observation characters.")


_BUILTINS = {
    "deepseek": ("https://api.deepseek.com/v1", "deepseek-flash", "DEEPSEEK_API_KEY"),
    "openai": ("https://api.openai.com/v1", "gpt-6.1-terra", "OPENAI_API_KEY"),
}
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def _check_url(url, *, local_only):
    if (
        not isinstance(url, str)
        or not url.isascii()
        or not url.isprintable()
        or any(c in url for c in (" ", "\\", "#", "?", "@"))
    ):
        raise ValueError(
            "Use a plain service URL without credentials or query parameters."
        )
    parts = urlsplit(url)
    local = parts.hostname in _LOOPBACK
    if (
        not parts.hostname
        or parts.port == 0
        or (local_only and not local)
        or not (parts.scheme == "https" or (local and parts.scheme == "http"))
    ):
        raise ValueError(
            "Use HTTPS for remote endpoints or a loopback URL for local services."
        )


@dataclass(frozen=True)
class Model:
    """A single explicit destination. Only fixed official URLs inherit vendor keys."""

    provider: str
    model: str
    base_url: str = field(repr=False)
    api_key: str | None = field(default=None, repr=False, compare=False)
    vision: bool = False
    transcription_model: str | None = None
    tokenizer_path: str | None = field(default=None, repr=False)
    proxy: str | None = field(default=None, repr=False)

    def __post_init__(self):
        if not isinstance(self.model, str) or not self.model.strip():
            raise ValueError("A model name is required.")
        if isinstance(self.base_url, str):
            object.__setattr__(self, "base_url", self.base_url.rstrip("/"))
        if self.provider in _BUILTINS:
            if self.base_url != _BUILTINS[self.provider][0]:
                raise ValueError("Use Model.compatible for custom service URLs.")
        elif self.provider in ("compatible", "local", "sglang"):
            _check_url(self.base_url, local_only=self.provider != "compatible")
        elif self.provider != "whisper":
            raise ValueError("Unsupported provider.")
        if self.api_key is not None and (
            not isinstance(self.api_key, str)
            or not self.api_key
            or not self.api_key.isascii()
            or not self.api_key.isprintable()
            or any(c.isspace() for c in self.api_key)
        ):
            raise ValueError(
                "An explicitly supplied API key must be nonempty and printable."
            )
        if type(self.vision) is not bool:
            raise ValueError("vision must be a boolean.")
        if self.provider == "sglang" and not self.tokenizer_path:
            raise ValueError("A local tokenizer directory is required for SGLang.")
        if self.proxy is not None:
            _check_url(self.proxy, local_only=True)
            parts = urlsplit(self.proxy)
            if (
                self.provider not in _BUILTINS
                or parts.scheme != "http"
                or not parts.port
                or parts.path not in ("", "/")
            ):
                raise ValueError(
                    "Use a loopback HTTP CONNECT proxy for a hosted provider."
                )

    @classmethod
    def deepseek(cls, model="deepseek-flash", *, api_key=None, proxy=None):
        return cls(
            "deepseek",
            model,
            _BUILTINS["deepseek"][0],
            api_key,
            vision=model == "deepseek-flash",
            transcription_model="tools/asr",
            proxy=proxy,
        )

    @classmethod
    def openai(
        cls,
        model="gpt-6.1-terra",
        *,
        api_key=None,
        vision=True,
        transcription_model="gpt-transcribe",
        proxy=None,
    ):
        return cls(
            "openai",
            model,
            _BUILTINS["openai"][0],
            api_key,
            vision,
            transcription_model,
            proxy=proxy,
        )

    @classmethod
    def compatible(
        cls, base_url, model, *, api_key=None, vision=False, transcription_model=None
    ):
        """Custom OpenAI-style chat service. Configure supported capabilities explicitly."""
        return cls(
            "compatible",
            model,
            base_url,
            api_key,
            vision,
            transcription_model,
        )

    @classmethod
    def local(
        cls, base_url, model, *, vision=False, api_key=None, transcription_model=None
    ):
        """OpenAI-compatible loopback server; include /v1 in base_url if required."""
        return cls("local", model, base_url, api_key, vision, transcription_model)

    @classmethod
    def sglang(cls, base_url, tokenizer_path):
        """Local Root using SGLang's native token protocol, with an SDK sandbox."""
        return cls("sglang", "sglang", base_url, tokenizer_path=str(tokenizer_path))

    @classmethod
    def whisper(cls, model_path):
        """Use a local faster-whisper model directory, on CUDA, without downloading."""
        if not model_path:
            raise ValueError("Supply a local faster-whisper model directory.")
        return cls("whisper", "faster-whisper", "", tokenizer_path=str(model_path))

    def resolved(self, shared=None):
        if self.api_key is not None or self.provider not in _BUILTINS:
            return self
        key = (
            shared
            if shared is not None
            else os.environ.get(_BUILTINS[self.provider][2])
        )
        # A malformed environment value must not block offline previews or cache reads.
        if key and (
            not key.isascii()
            or not key.isprintable()
            or any(ch.isspace() for ch in key)
        ):
            key = None
        return replace(self, api_key=key or None)

    def check(self, role, *, images=False):
        if (
            (self.provider == "whisper" and role != "asr")
            or (self.provider == "sglang" and role != "root")
            or (images and not self.vision)
            or (
                role == "asr"
                and not self.transcription_model
                and self.provider != "whisper"
            )
        ):
            raise PMMError(
                "unsupported",
                f"Configured service does not support {role} inputs.",
                role=role,
            )
        if self.provider in _BUILTINS and not self.api_key:
            env = _BUILTINS[self.provider][2]
            raise PMMError(
                "credentials", f"Set {env} or supply a key for {role}.", role=role
            )

    @property
    def destination(self):
        return urlsplit(self.base_url).netloc or "local CUDA"

    def cache_id(self, role):
        # Reuse paid work only for the same service, prompts and model. Store no URL or key.
        name = (
            (self.transcription_model or self.tokenizer_path)
            if role == "asr"
            else self.model
        )
        version = "pmm-writer-v3" if role == "writer" else "pmm-writer-v2"
        identity = [self.provider, self.base_url, name, role, version]
        return hashlib.sha256(json.dumps(identity).encode()).hexdigest()


def resolve_roles(provider, api_key, model, base_url, root, writer, submodel, asr):
    if isinstance(provider, Model):
        if any(x is not None for x in (api_key, model, base_url)):
            raise ValueError(
                "Pass credentials and model options on the Model instance."
            )
        default = provider
    elif provider in _BUILTINS:
        if base_url is not None:
            raise ValueError("Use provider='compatible' for custom destinations.")
        factory = Model.deepseek if provider == "deepseek" else Model.openai
        default = factory(model or _BUILTINS[provider][1], api_key=api_key)
    elif provider in ("compatible", "local"):
        if not base_url or not model:
            raise ValueError("Supply base_url and model for a custom service.")
        factory = Model.compatible if provider == "compatible" else Model.local
        default = factory(base_url, model, api_key=api_key)
    else:
        raise ValueError("Unknown provider.")
    result = {}
    for role, choice in {
        "root": root,
        "writer": writer,
        "submodel": submodel,
        "asr": asr,
    }.items():
        cfg = default if choice is None else choice
        if not isinstance(cfg, Model):
            raise TypeError(
                f"{role} must be a Model. Set asr=False on load() to disable ASR."
            )
        share = (cfg.provider, cfg.base_url) == (default.provider, default.base_url)
        result[role] = cfg.resolved(default.api_key if share else None)
    return result
