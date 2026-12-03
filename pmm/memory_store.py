"""Read a video's memory records and resolve its clip paths."""

import json
from pathlib import Path
from typing import NamedTuple


class Clip(NamedTuple):
    path: Path
    t0: float
    t1: float


def fmt_time(value):
    day = int(value // 86400) + 1
    seconds = int(value % 86400)
    return f"DAY{day} {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


class MemoryStore:
    def __init__(self, memory_dir: Path, videos_dir: Path | None = None):
        self.memory_dir = Path(memory_dir).resolve()
        self.videos_dir = (
            Path(videos_dir).resolve() if videos_dir is not None else self.memory_dir / "videos"
        )

    def context_path(self, video_id: str) -> Path:
        if not video_id or video_id in {".", ".."} or Path(video_id).name != video_id:
            raise ValueError("Invalid video identifier")
        return self.memory_dir / "contexts" / f"{video_id}.json"

    def clips(self, video_id: str) -> list[Clip]:
        table = self.context_path(video_id).with_suffix(".clips.json")
        rows = json.loads(table.read_text(encoding="utf-8"))
        return [Clip(self.clip_path(row["path"]), row["t0"], row["t1"]) for row in rows]

    def load(self, video_id: str, query_time: float | None = None) -> tuple[dict, list[Clip]]:
        context = json.loads(self.context_path(video_id).read_text(encoding="utf-8"))
        clips = self.clips(video_id)
        if query_time is not None:
            for key, value in context.items():
                if isinstance(value, list):
                    context[key] = [row for row in value if row["t1"] <= query_time]
            context["video"].update(now_s=query_time, now=fmt_time(query_time))
        return context, clips

    def clip_path(self, value: str) -> Path:
        path = Path(value)
        if not path.parts or path.is_absolute() or ".." in path.parts:
            raise ValueError("Clip paths must be relative to the video directory")
        return self.videos_dir / path
