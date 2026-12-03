import json
import math

import pytest

from pmm import MemoryStore
from pmm.frames import FrameBatch
from pmm.memory import VideoSource, build_memory
from pmm.memory.asr import TextRecord
from pmm.memory_store import Clip


def test_memory_uses_evidence_boundaries_and_reuses_published_video(tmp_path, monkeypatch):
    calls = []
    all_frames = [
        (2.0, b"first"), (9.0, b"early"), (10.0, b"edge"), (14.0, b"second"),
        (22.0, b"third"), (32.0, b"fourth"),
    ]

    class Frames:
        def frames(self, clips, start, end):
            assert end < round(end) and end > round(end) - 1e-10
            # Include a boundary frame to exercise the post-decode filter.
            subset = [(stamp, png) for stamp, png in all_frames if start <= stamp <= round(end)]
            return FrameBatch([png for _, png in subset], [stamp for stamp, _ in subset])

    class Writer:
        def __init__(self, url, model):
            assert model.startswith("Qwen/")

        def caption(self, frames, lines, prompt):
            calls.append(("caption", frames, lines))
            return "synthetic caption"

        def summarize(self, children, prompt):
            calls.append(("summary", children))
            return "synthetic summary"

        def close(self):
            pass

    def unexpected_asr():
        raise AssertionError("ASR must be skipped for supplied transcripts")

    from pmm.memory import build
    monkeypatch.setattr(build, "FrameStore", Frames)
    monkeypatch.setattr(build, "Writer", Writer)
    # The builder can construct an idle adapter, but must not transcribe supplied text.
    class IdleAsr:
        def transcribe(self, clip):
            unexpected_asr()

    monkeypatch.setattr(build, "WhisperAsr", IdleAsr)
    input_path = tmp_path / "synthetic.mp4"
    input_path.write_bytes(b"synthetic clip")
    before = TextRecord(7.0, 10.0, "first line")
    across = TextRecord(9.5, 12.0, "spanning line")
    after = TextRecord(10.0, 11.0, "second line")
    source = VideoSource("synthetic", [Clip(input_path, 0, 40)], [before, across, after])
    out = tmp_path / "memory"
    build_memory([source], out, writer_url="http://localhost")
    store = MemoryStore(out)
    context, clips = store.load("synthetic")
    assert calls[0] == ("caption", [b"first", b"early"], [before, across])
    assert calls[1] == ("caption", [b"edge", b"second"], [across, after])
    assert [(r["t0"], r["t1"]) for r in context["caption_10s"]] == [
        (2.0, 12.0), (9.5, math.nextafter(14.0, math.inf)),
        (22.0, math.nextafter(22.0, math.inf)), (32.0, math.nextafter(32.0, math.inf)),
    ]
    assert [(r["t0"], r["t1"]) for r in context["caption_30s"]] == [
        (2.0, math.nextafter(22.0, math.inf)), (32.0, math.nextafter(32.0, math.inf)),
    ]
    assert context["caption_1h"][0]["t0"] == 2.0
    assert context["caption_1h"][0]["t1"] == math.nextafter(32.0, math.inf)
    assert store.load("synthetic", query_time=12)[0]["caption_10s"] == context["caption_10s"][:1]
    expected_media = store.videos_dir / "synthetic/0.mp4"
    assert clips[0].path == expected_media and expected_media.read_bytes() == b"synthetic clip"
    assert json.loads(store.context_path("synthetic").with_suffix(".clips.json").read_bytes())[0]["path"] == "synthetic/0.mp4"

    observed = list(calls)
    build_memory([source], out, writer_url="http://localhost")
    assert calls == observed
    with pytest.raises(ValueError, match="build identity differs"):
        build_memory([source], out, writer_url="http://localhost", asr=False)
    manifest = (out / "build.json").read_text()
    assert "transcript_sha256" in manifest and "spanning line" not in manifest
