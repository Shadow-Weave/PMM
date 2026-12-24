"""Tiny local recordings and v0.1-compatible files. No research package needed."""

import json
import shutil
import subprocess
from types import SimpleNamespace

import pytest


@pytest.fixture
def memory(tmp_path):
    memory_dir = tmp_path / "memory"
    clips = memory_dir / "contexts"
    clips.mkdir(parents=True)
    context = {
        "video": {"id": "synthetic", "duration_s": 4.0},
        "asr": [{"t0": 0.5, "t1": 1.0, "text": "A bell rings."}],
        "caption_10s": [
            {"t0": 0.0, "t1": 2.0, "text": "A small circle."},
            {"t0": 2.0, "t1": 4.0, "text": "A small square."},
        ],
    }
    (clips / "synthetic.json").write_text(json.dumps(context), encoding="utf-8")
    (clips / "synthetic.clips.json").write_text(
        json.dumps([{"path": "synthetic/clip.mp4", "t0": 0.0, "t1": 4.0}]), encoding="utf-8"
    )
    return SimpleNamespace(
        memory_dir=memory_dir,
        videos_dir=memory_dir / "videos",
        context_path=lambda name: clips / f"{name}.json",
    )


@pytest.fixture
def video(memory):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        pytest.skip("ffmpeg is required to generate the synthetic video")
    file = memory.videos_dir / "synthetic" / "clip.mp4"
    file.parent.mkdir(parents=True)
    subprocess.run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i",
            "testsrc2=size=64x48:rate=4", "-t", "4", "-c:v", "mpeg4", str(file),
        ],
        check=True,
    )
    return file
