"""Select WorldMM frames and optionally cache the resulting PNGs."""

import hashlib
import io
import json
import math
import os
import sys
import tempfile
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class VideoMeta:
    fps: float
    count: int

    def __post_init__(self):
        if (
            isinstance(self.fps, bool)
            or not isinstance(self.fps, (int, float))
            or not math.isfinite(self.fps)
            or self.fps <= 0
            or type(self.count) is not int
            or self.count <= 0
        ):
            raise ValueError("Invalid video metadata")


class FrameReader(Protocol):
    meta: VideoMeta

    def decode(self, indices: list[int]) -> list: ...
    def close(self): ...


class FrameSource(Protocol):
    def open(self, path: Path) -> FrameReader: ...


class DecordSource:
    def open(self, path):
        from decord import VideoReader, cpu

        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)

        class Reader:
            meta = VideoMeta(reader.get_avg_fps(), len(reader))

            def decode(self, indices):
                from PIL import Image

                return [Image.fromarray(array) for array in reader.get_batch(indices).asnumpy()]

            def close(self):
                nonlocal reader
                reader = None

        return Reader()


@dataclass
class FrameBatch:
    pngs: list[bytes]
    timestamps: list[float]


def linspace_indices(first, last, count):
    import numpy as np

    return np.linspace(first, last, count, dtype=int).tolist()


def frame_indices(meta, t0, t1, cap=True):
    duration = meta.count / meta.fps
    start = max(0.0, min(t0, duration))
    end = max(start, min(t1, duration))
    first, last = int(start * meta.fps), min(int(end * meta.fps), meta.count - 1)
    if first >= last:
        return []
    indices = list(range(first, last + 1, max(1, int(meta.fps))))
    return linspace_indices(first, last, 64) if cap and len(indices) > 64 else indices


def encode_png(image):
    from PIL import Image

    image = image.copy()
    image.thumbnail((512, 512), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def valid_png(value):
    from PIL import Image

    try:
        with Image.open(io.BytesIO(value)) as image:
            if image.format != "PNG" or max(image.size) > 512:
                return False
            image.verify()
        return True
    except (OSError, ValueError, SyntaxError):
        return False


def _write_atomic(path, value):
    descriptor, name = tempfile.mkstemp(dir=path.parent, prefix=".frame-")
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(value)
        os.replace(name, path)
    finally:
        Path(name).unlink(missing_ok=True)


class FrameStore:
    def __init__(self, *, cache=None, source: FrameSource | None = None):
        self.source = source if source is not None else DecordSource()
        self.cache = Path(cache) if cache is not None else None
        if self.cache is not None:
            decoder = "eva-decord" if sys.platform == "darwin" else "decord"
            source_version = version(decoder) if source is None else type(source).__qualname__
            self.version = ["worldmm-512-lanczos-v1", source_version, version("Pillow")]

    def _directory(self, path):
        path = Path(path).resolve()
        stat = path.stat()
        identity = json.dumps([str(path), stat.st_size, stat.st_mtime_ns, self.version])
        return self.cache / hashlib.sha1(identity.encode()).hexdigest()

    def frames(self, clips, t0, t1):
        if not all(math.isfinite(x) for x in (t0, t1)) or t1 < t0:
            raise ValueError("Invalid frame interval")
        clips = sorted((clip for clip in clips if clip[1] <= t1 and clip[2] >= t0), key=lambda c: c[1])
        candidates = []
        readers = {}
        directories = {}

        with ExitStack() as resources:
            def open_reader(plan):
                if plan not in readers:
                    reader = self.source.open(Path(clips[plan][0]))
                    resources.callback(reader.close)
                    readers[plan] = reader
                return readers[plan]

            for plan, (path, start, end) in enumerate(clips):
                if self.cache is None:
                    meta = open_reader(plan).meta
                else:
                    directory = self._directory(path)
                    directories[plan] = directory
                    meta_path = directory / "meta.json"
                    try:
                        meta = VideoMeta(**json.loads(meta_path.read_text()))
                    except (FileNotFoundError, ValueError, TypeError):
                        meta = open_reader(plan).meta
                        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
                        _write_atomic(meta_path, json.dumps(asdict(meta)).encode())
                indices = frame_indices(
                    meta, max(t0, start) - start, min(t1, end) - start, len(clips) == 1
                )
                candidates.extend((start + index / meta.fps, plan, index) for index in indices)

            candidates.sort(key=lambda row: row[0])
            if len(candidates) > 64:
                candidates = [candidates[i] for i in linspace_indices(0, len(candidates) - 1, 64)]
            selected = {}
            for _, plan, index in candidates:
                selected.setdefault(plan, []).append(index)

            decoded = {}
            for plan, indices in selected.items():
                directory = directories.get(plan)
                values, missing = {}, []
                for index in indices:
                    if directory is None:
                        missing.append(index)
                        continue
                    try:
                        cached = (directory / f"{index}.png").read_bytes()
                    except FileNotFoundError:
                        missing.append(index)
                        continue
                    if valid_png(cached):
                        values[index] = cached
                    else:
                        missing.append(index)
                if missing:
                    images = open_reader(plan).decode(missing)
                    if len(images) != len(missing):
                        raise ValueError("Frame decode count mismatch")
                    for index, image in zip(missing, images, strict=True):
                        values[index] = encode_png(image)
                        if directory is not None:
                            _write_atomic(directory / f"{index}.png", values[index])
                decoded[plan] = values

        return FrameBatch(
            [decoded[plan][index] for _, plan, index in candidates],
            [timestamp for timestamp, _, _ in candidates],
        )
