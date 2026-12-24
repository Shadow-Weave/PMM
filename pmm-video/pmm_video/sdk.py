"""Public entry point for video memory and open-ended questions."""

import sys
import threading
from pathlib import Path

from .cloud import Operations
from .config import Limits, PMMError, positive, resolve_roles
from .library import Library
from .video import Video


def _notice(message):
    print(message, file=sys.stderr)


class PMM:
    """Configure clients without loading weights, writing files or sending requests.

    An environment key is used only for its vendor's built-in URL. Use a Model
    instance to override one role or supply a compatible service as the default.
    see_max_size caps the longer edge of review frames (1–2048 pixels,
    default 512). It never upscales a frame or changes the writer or its cache.
    """

    def __init__(
        self,
        api_key=None,
        *,
        provider="deepseek",
        model=None,
        base_url=None,
        root=None,
        writer=None,
        submodel=None,
        asr=None,
        cache_dir=None,
        max_concurrency=4,
        max_requests=None,
        max_retries=1,
        timeout=120,
        limits=None,
        see_fps=1.0,
        frame_limit=64,
        see_max_size=512,
        progress=None,
        notice=None,
    ):
        positive("max_concurrency", max_concurrency, integer=True)
        if max_requests is not None:
            positive("max_requests", max_requests, integer=True)
        positive("max_retries", max_retries, integer=True, allow_zero=True)
        positive("timeout", timeout)
        positive("see_fps", see_fps)
        positive("frame_limit", frame_limit, integer=True)
        positive("see_max_size", see_max_size, integer=True)
        if see_max_size > 2048:
            raise ValueError("see_max_size cannot exceed 2048 pixels.")
        if frame_limit > 64 or see_fps > 60 or max_retries > 5:
            raise ValueError("Use at most 64 frames, 60 fps and 5 retries.")
        if limits is not None and not isinstance(limits, Limits):
            raise ValueError("limits must be a Limits instance.")
        for cb in (progress, notice):
            if cb is not None and not callable(cb):
                raise ValueError("progress and notice must be callables.")
        self.max_concurrency = max_concurrency
        self.max_requests = max_requests
        self.max_retries = max_retries
        self.timeout = timeout
        self.limits = limits or Limits()
        self.frame_limit = frame_limit
        self.see_fps = see_fps
        self.see_max_size = see_max_size
        self.progress = progress
        self.notice = notice if notice is not None else _notice
        self.roles = resolve_roles(
            provider, api_key, model, base_url, root, writer, submodel, asr
        )
        self.cache_dir = (
            Path(cache_dir) if cache_dir is not None else Path.home() / ".cache" / "pmm-video"
        )
        self._models_lock = threading.Lock()
        self._speech = self._root_codec = None
        self._library = Library(
            self.cache_dir,
            writer_id=self.roles["writer"].cache_id("writer"),
            asr_id=self.roles["asr"].cache_id("asr"),
            max_concurrency=max_concurrency,
        )

    def _operations(self, budget=None):
        return Operations(self, budget)

    def preview(self, source, **options):
        """Plan a build locally. Accepts the same inputs and options as load()."""
        plan = self._library.preview(source, **options)
        plan["services"] = {
            k: {
                "provider": v.provider,
                "destination": v.destination,
                "loopback_proxy": v.proxy is not None,
                "model": (v.transcription_model or v.model) if k == "asr" else v.model,
            }
            for k, v in self.roles.items()
        }
        plan["build_inputs"] = {}
        if plan["needs_asr"]:
            plan["build_inputs"]["asr"] = "audio"
        if plan["needs_writer"]:
            plan["build_inputs"]["writer"] = "sampled frames, captions and available transcript"
        plan["question_inputs"] = {
            "root": "question and execution observations",
            "submodel": "selected frames and text subtasks if requested",
        }
        plan["max_requests"] = self.max_requests
        plan["api_calls"] = 0
        return plan

    def load(
        self,
        source,
        *,
        timeline=None,
        fps=1,
        window_size=10,
        asr="auto",
        timezone=None,
        rebuild=False,
    ):
        """Open or build a video memory. New work may incur provider charges."""
        return self._load(
            source,
            timeline=timeline,
            fps=fps,
            window_size=window_size,
            asr=asr,
            timezone=timezone,
            rebuild=rebuild,
        )

    def _load(self, source, *, budget=None, **options):
        with self._operations(budget) as ops:
            collection = self._library.load(source, ops, **options)
            return Video(self, collection, ops.usage)

    def combine(self, /, **timelines):
        """Share named Video snapshots without rebuilding or joining their clocks.

        Use source=group_name to look across a continuous or real-time group.
        Use a full source ID from context["sources"] to select just one file.
        """
        from .combined import Combined

        if not all(isinstance(video, Video) for video in timelines.values()):
            raise ValueError("Each timeline must be a loaded Video.")
        groups = {name: video._collection for name, video in timelines.items()}
        with self._operations() as ops:
            return Video(self, Combined(self._library, groups), ops.usage)

    def load_memory(self, path, *, video_id=None, videos_dir=None, query_time=None, sources=None):
        """Open a single or combined export, or a research memory, without rebuilding.

        For a combination, rebind files with sources={full_source_id: path}.
        """
        with self._operations() as ops:
            collection = self._library.load_memory(
                path,
                video_id=video_id,
                videos_dir=videos_dir,
                query_time=query_time,
                sources=sources,
            )
            return Video(self, collection, ops.usage)

    def _codec(self):
        with self._models_lock:
            if self._root_codec is None:
                from ._qwen import Codec, load_tokenizer

                cfg = self.roles["root"]
                try:
                    self._root_codec = Codec(load_tokenizer(cfg.tokenizer_path))
                except (OSError, ImportError, RuntimeError, ValueError):
                    raise PMMError(
                        "configuration",
                        "Install pmm-video[sglang] and use a local Qwen3.5 tokenizer for SGLang.",
                        role="root",
                    ) from None
            return self._root_codec

    def _whisper(self):
        with self._models_lock:
            if self._speech is None:
                path = Path(self.roles["asr"].tokenizer_path)
                try:
                    import ctranslate2
                    from faster_whisper import WhisperModel

                    if not path.is_dir() or not ctranslate2.get_cuda_device_count():
                        raise RuntimeError
                    self._speech = WhisperModel(
                        str(path), device="cuda", compute_type="float16", local_files_only=True
                    )
                except (ImportError, OSError, ValueError, RuntimeError):
                    raise PMMError(
                        "configuration",
                        "Local ASR requires pmm-video[asr], a local model directory and CUDA.",
                        role="asr",
                    ) from None
            return self._speech
