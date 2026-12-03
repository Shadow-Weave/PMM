"""Build the WorldMM caption hierarchy and publish reusable memory."""

from dataclasses import asdict, dataclass
import fcntl
import hashlib
import json
import math
from pathlib import Path
import shutil
from contextlib import ExitStack

from .._io import write_atomic, write_json
from ..frames import FrameStore
from ..memory_store import Clip, MemoryStore
from .asr import ASR_MODEL, ASR_REVISION, TextRecord, WhisperAsr
from .prompts import caption_prompt, summary_prompt
from .writer import CAPTION_MAX_TOKENS, SUMMARY_MAX_TOKENS, TEMPERATURE, WRITER_MODEL, Writer

LAYERS = {
    "caption_30s": 30,
    "caption_3min": 180,
    "caption_10min": 600,
    "caption_1h": 3600,
}


@dataclass(frozen=True)
class VideoSource:
    video_id: str
    clips: list[Clip]
    transcript: list[TextRecord] | None = None
    profile: str = "general"


def windows(start, end, seconds):
    index = 0
    while start + index * seconds < end:
        t0 = start + index * seconds
        yield t0, min(end, t0 + seconds)
        index += 1


def _duration(source):
    if not source.clips or source.profile not in {"general", "egocentric"}:
        raise ValueError("Memory requires clips and a known prompt profile")
    previous = 0
    for clip in source.clips:
        if not (
            math.isfinite(clip.t0) and math.isfinite(clip.t1) and 0 <= previous <= clip.t0 < clip.t1
        ):
            raise ValueError("Clips must be ordered nonoverlapping logical intervals")
        previous = clip.t1
    return previous


def _validate_records(records, duration):
    previous = -1
    for row in records:
        if not (
            math.isfinite(row.t0) and math.isfinite(row.t1) and 0 <= row.t0 < row.t1 <= duration
            and previous <= row.t0 and isinstance(row.text, str) and row.text.strip()
        ):
            raise ValueError("Invalid memory text interval")
        previous = row.t0


def _source_identity(source):
    clips = []
    for clip in source.clips:
        path = Path(clip.path).resolve()
        stat = path.stat()
        clips.append([str(path), clip.t0, clip.t1, stat.st_size, stat.st_mtime_ns])
    text = source.transcript
    transcript = None if text is None else hashlib.sha256(
        json.dumps([asdict(row) for row in text], allow_nan=False).encode()
    ).hexdigest()
    return {"clips": clips, "transcript_sha256": transcript, "profile": source.profile}


def _transcript(source, clips, asr):
    if source.transcript is not None:
        return list(source.transcript), "official"
    if asr is None:
        return [], "none"
    rows = []
    origin = "none"
    for clip in clips:
        values = asr.transcribe(clip)
        if values is not None:
            rows.extend(values)
            origin = "whisper"
    rows.sort(key=lambda row: (row.t0, row.t1))
    return rows, origin


def _captions(source, clips, rows, frames, writer):
    prompt = caption_prompt(source.profile)
    for clip in clips:
        for t0, t1 in windows(clip.t0, clip.t1, 10):
            batch = frames.frames([clip], t0, math.nextafter(t1, -math.inf))
            selected = [
                (stamp, png) for stamp, png in zip(batch.timestamps, batch.pngs, strict=True)
                if t0 <= stamp < t1
            ]
            lines = [row for row in rows if row.t0 < t1 and row.t1 > t0]
            if not selected and not lines:
                continue
            bounds = [
                (stamp, min(clip.t1, math.nextafter(stamp, math.inf))) for stamp, _ in selected
            ] + [(row.t0, row.t1) for row in lines]
            reply = writer.caption([png for _, png in selected], lines, prompt)
            yield TextRecord(min(a for a, _ in bounds), max(b for _, b in bounds), reply.strip())


def _context(source, clips, asr, frames, writer, duration):
    rows, origin = _transcript(source, clips, asr)
    _validate_records(rows, duration)
    context = {
        "video": {
            "video_id": source.video_id, "duration_s": duration,
            "duration_source": "logical", "asr_source": origin,
        },
        "asr": [asdict(row) for row in rows],
    }
    current = list(_captions(source, clips, rows, frames, writer))
    _validate_records(current, duration)
    context["caption_10s"] = [asdict(row) for row in current]
    for layer, seconds in LAYERS.items():
        prompt = summary_prompt(source.profile, layer, seconds)
        groups = {}
        for row in current:
            groups.setdefault(int(row.t0 // seconds), []).append(row)
        current = [
            TextRecord(
                min(row.t0 for row in children), max(row.t1 for row in children),
                writer.summarize(children, prompt).strip(),
            )
            for children in groups.values()
        ]
        _validate_records(current, duration)
        context[layer] = [asdict(row) for row in current]
    return context


def _copy_clips(source, store):
    for index, clip in enumerate(source.clips):
        incoming = Path(clip.path).resolve()
        target = store.videos_dir / source.video_id / (str(index) + incoming.suffix)
        if not target.is_file():
            with incoming.open("rb") as stream:
                write_atomic(target, lambda out: shutil.copyfileobj(stream, out))
        elif target.stat().st_size != incoming.stat().st_size:
            raise ValueError("Copied clip differs in size")
        yield Clip(target, clip.t0, clip.t1)


def build_memory(
    videos: list[VideoSource], out: Path, *, writer_url: str,
    writer_model: str = WRITER_MODEL, asr: bool = True,
) -> None:
    store = MemoryStore(out)
    settings = {
        "writer_url": writer_url, "writer_model": writer_model, "temperature": TEMPERATURE,
        "window_s": 10, "fps": 1, "long_edge": 512, "layers": LAYERS,
        "caption_max_tokens": CAPTION_MAX_TOKENS, "summary_max_tokens": SUMMARY_MAX_TOKENS,
        "asr": {
            "enabled": asr, "model": ASR_MODEL, "revision": ASR_REVISION, "compute_type": "float16",
            "vad_filter": True, "condition_on_previous_text": True,
        },
    }
    sources = {}
    for video in videos:
        path = store.context_path(video.video_id)
        if video.video_id in sources:
            raise ValueError("Duplicate video identifier")
        sources[video.video_id] = (video, path, _duration(video), _source_identity(video))

    store.memory_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    manifest = store.memory_dir / "build.json"
    with ExitStack() as resources:
        lock = resources.enter_context((store.memory_dir / ".build.lock").open("a"))
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if manifest.exists():
            state = json.loads(manifest.read_bytes())
            if state["settings"] != settings:
                raise ValueError("Memory build identity differs")
        else:
            contexts = store.memory_dir / "contexts"
            if contexts.exists() and any(contexts.iterdir()):
                raise ValueError("Memory outputs have no build identity")
            state = {"settings": settings, "videos": {}}
        identities = state["videos"]
        for vid, (_, _, _, identity) in sources.items():
            if vid in identities and identities[vid] != identity:
                raise ValueError("Memory video identity differs")
        identities.update({vid: entry[3] for vid, entry in sources.items()})
        write_json(manifest, state)

        frames = FrameStore()
        transcriber = WhisperAsr() if asr else None
        writer = None
        for source, path, duration, _ in sources.values():
            if path.is_file():
                try:
                    clips = store.clips(source.video_id)
                    if clips and all(clip.path.is_file() for clip in clips):
                        continue
                except FileNotFoundError:
                    pass
            if writer is None:
                writer = Writer(writer_url, writer_model)
                resources.callback(writer.close)
            clips = list(_copy_clips(source, store))
            context = _context(source, clips, transcriber, frames, writer, duration)
            write_json(path.with_suffix(".clips.json"), [
                {"path": str(clip.path.relative_to(store.videos_dir)), "t0": clip.t0, "t1": clip.t1}
                for clip in clips
            ])
            write_json(path, context)
