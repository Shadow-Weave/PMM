"""Local, timestamp-based PyAV decoding. All intervals are half-open."""

import io
import math
import re
import wave
from contextlib import contextmanager
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from .cache import stamp

SPEECH_BOUNDS = "window_end"


@dataclass(frozen=True)
class Frame:
    png: bytes
    source: str
    video: str
    time: float
    local_time: float
    start: float
    end: float


@contextmanager
def _open(path):
    import av

    # A local file descriptor avoids treating the path as an FFmpeg URL.
    try:
        with (
            Path(path).open("rb") as fp,
            av.open(
                fp,
                options={
                    "protocol_whitelist": "file",
                    "format_whitelist": "mov,matroska,webm,avi,mpegts,mpeg,flv",
                },
            ) as container,
        ):
            if not container.streams.video:
                raise ValueError("Expected a video stream.")
            yield container, container.streams.video[0]
    except av.FFmpegError:
        raise ValueError("Cannot decode this video.") from None


def _packet_end(path):
    """Fall back to video packets when the demuxer has no track duration."""
    with _open(path) as (container, video):
        last = max(
            (
                (p.pts, p.duration or 0)
                for p in container.demux(video)
                if p.pts is not None
            ),
            default=None,
        )
        if last is None:
            raise ValueError("Cannot determine video duration.")
        pts, duration = last
        if duration:
            return (pts + duration) * video.time_base
        if video.average_rate:
            return pts * video.time_base + 1 / video.average_rate
        raise ValueError("Cannot determine the last frame's duration.")


@lru_cache(maxsize=128)
def _clock(path, state):
    """Use one clock for probing, frame seeks and audio, keyed by file version."""
    with _open(path) as (container, video):
        first = next(container.decode(video), None)
        if first is None:
            raise ValueError("No decodable video frames.")
        origin = first.pts if first.pts is not None else (video.start_time or 0)
        start = origin * video.time_base
        # Matroska's per-track DURATION is an end timestamp. FFmpeg can
        # substitute the container length when the video starts late.
        tag = video.metadata.get("DURATION", "")
        parts = re.fullmatch(r"(\d{1,6}):([0-5]\d):([0-5]\d)(?:\.(\d{1,9}))?", tag)
        if parts and "matroska" in container.format.name:
            h, m, s, fraction = parts.groups()
            end = int(h) * 3600 + int(m) * 60 + int(s) + float("0." + (fraction or "0"))
            seconds = round(end - float(start), 9)
        elif video.duration and origin == (video.start_time or 0):
            seconds = float(video.duration * video.time_base)
        else:
            seconds = float(_packet_end(path) - start)
        if not math.isfinite(seconds) or seconds <= 0:
            raise ValueError("Cannot determine video duration.")
        if stamp(path) != state:
            raise ValueError("Video changed while reading its timestamps.")
        return seconds, bool(container.streams.audio), origin


def probe(path):
    path = Path(path)
    seconds, has_audio, _ = _clock(path, stamp(path))
    return seconds, has_audio


def _png(frame, max_size=512):
    from PIL import Image

    image = frame.to_image()
    if frame.rotation:
        image = image.rotate(frame.rotation, expand=True)
    image.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return stream.getvalue()


def sample(
    path, start, end, *, fps=1, limit=64, targets=None, active_if_empty=False, max_size=512
):
    """Sample presentation starts. Indexing can also use a frame visible at start."""
    path = Path(path)
    if not (
        math.isfinite(start)
        and math.isfinite(end)
        and 0 <= start < end
        and math.isfinite(fps)
        and fps > 0
        and type(limit) is int
        and limit > 0
    ):
        raise ValueError("Invalid sampling interval or rate.")
    if targets is None:
        stride = max(1 / fps, (end - start) / limit)
        targets = [start + i * stride for i in range(limit) if start + i * stride < end]
    if not targets:
        return
    with _open(path) as (container, stream):
        origin = _clock(path, stamp(path))[2]
        if targets[0] > 0:
            container.seek(origin + int(targets[0] / stream.time_base), stream=stream)
        i = 0
        active = None
        for frame in container.decode(stream):
            if frame.pts is None:
                continue
            t = float((frame.pts - origin) * stream.time_base)
            if t >= end:
                break
            if t < start:
                # At fractional frame rates a final window can fall entirely
                # inside the display time of the last frame. Never bridge gaps.
                if active_if_empty:
                    stop = (
                        frame.pts - origin + (frame.duration or 0)
                    ) * stream.time_base
                    active = frame if float(stop) > start else None
                continue
            if t + 1e-9 < targets[i]:
                continue
            active = None
            yield t, _png(frame, max_size)
            while i < len(targets) and targets[i] <= t + 1e-9:
                i += 1
            if i == len(targets):
                break
        if i == 0 and active is not None:
            # This is the writer's display sample time. Public lookups keep PTS.
            yield start, _png(active, max_size)


def _wav(pcm):
    output = io.BytesIO()
    with wave.open(output, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(pcm)
    return output.getvalue()


def audio_windows(path, seconds):
    """Mono PCM, aligned to the video clock. Clip overlapping PTS and pad gaps."""
    import av

    path = Path(path)
    if not 0 < seconds <= 120 or round(seconds * 16000) < 1:
        raise ValueError("Audio windows must be at most 120 seconds.")
    size = round(seconds * 16000)
    buffer = bytearray()
    cursor = 0
    with _open(path) as (container, video):
        if not container.streams.audio:
            return
        duration, _, start = _clock(path, stamp(path))
        stop = round(duration * 16000)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
        origin = float(start * video.time_base)

        def mono():
            for frame in container.decode(audio=0):
                yield from resampler.resample(frame)
            yield from resampler.resample(None)
            yield None

        for frame in mono():
            if cursor >= stop:
                break
            pos = (
                stop
                if frame is None
                else (
                    round((frame.time - origin) * 16000)
                    if frame.pts is not None
                    else cursor
                )
            )
            while cursor < min(pos, stop):
                count = min(pos - cursor, stop - cursor, size - len(buffer) // 2)
                buffer.extend(bytes(2 * count))
                cursor += count
                if len(buffer) == size * 2:
                    yield _wav(buffer)
                    buffer.clear()
            if frame is None:
                break
            count = min(stop - cursor, pos + frame.samples - cursor)
            if count > 0:
                begin = (cursor - pos) * 2
                buffer.extend(bytes(frame.planes[0])[begin : begin + 2 * count])
                cursor += count
            while len(buffer) >= size * 2:
                yield _wav(buffer[: size * 2])
                del buffer[: size * 2]
        if buffer:
            yield _wav(buffer)


def _seconds(stamp):
    match = re.fullmatch(r"(?:(\d+):)?([0-5]\d):([0-5]\d)[.,](\d{3})", stamp)
    if not match:
        raise ValueError("Invalid subtitle timestamp.")
    h, m, s, ms = match.groups()
    return int(h or 0) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def subtitles(path, duration):
    sidecar_present = False
    for ext in (".srt", ".vtt"):
        file = path.with_suffix(ext)
        if file.is_symlink():
            raise ValueError("Expected a regular subtitle file.")
        if not file.exists():
            continue
        if not file.is_file():
            raise ValueError("Expected a regular subtitle file.")
        sidecar_present = True
        rows = []
        for cue in re.split(r"\n\s*\n", file.read_text(encoding="utf-8-sig").strip()):
            lines = cue.splitlines()
            if not lines:
                continue
            if ext == ".vtt" and (
                lines[0] in ("STYLE", "REGION")
                or re.match(r"^(?:WEBVTT|NOTE)(?:[ \t]|$)", lines[0])
            ):
                continue
            if "-->" not in lines[0]:
                lines.pop(0)
            if not lines or "-->" not in lines[0]:
                raise ValueError("Invalid subtitle cue.")
            left, right = lines[0].split("-->", 1)
            if not right.strip():
                raise ValueError("Invalid subtitle interval.")
            t0, t1 = _seconds(left.strip()), _seconds(right.split()[0])
            if t0 >= t1:
                raise ValueError("Invalid subtitle interval.")
            text = "\n".join(lines[1:])
            if not text.strip():
                continue
            if t0 < duration:
                if t1 > duration:
                    raise ValueError("Subtitle cue extends beyond the recording. Correct the sidecar timing.")
                rows.append({"t0": t0, "t1": t1, "text": text})
        if rows:
            return ext[1:], sorted(rows, key=lambda row: row["t0"])
    if sidecar_present:
        # Do not silently switch from a sidecar to sending the user's audio.
        raise ValueError("No applicable subtitle cues.")
    return None, []
