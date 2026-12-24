"""Local collection tests with deterministic writers and no model endpoints."""

import json
import shutil
from collections import Counter

import pytest
from pmm_video import media
from pmm_video.library import Library


class Ops:
    def __init__(self):
        self.calls = Counter()
        self.messages = []
        self.fail = None

    def preflight(self, **kw):
        self.needs = kw

    def cached(self, kind, n=1):
        self.calls["cached"] += n

    def progress(self, message):
        self.messages.append(message)

    def caption(self, frames, speech):
        self.calls["caption"] += 1
        if self.calls["caption"] == self.fail:
            raise RuntimeError("limit")
        return f"clip {frames[0][0]} {speech}"

    def summarize(self, layer, rows):
        self.calls[layer] += 1
        return f"summary {rows[0]['t0']} {rows[-1]['t1']}"

    def transcribe(self, wav):
        self.calls["asr"] += 1
        return "voice"


def library(tmp_path, writer="mock", n=1):
    return Library(tmp_path / "cache", writer_id=writer, asr_id="test", max_concurrency=n)


@pytest.mark.parametrize(
    "rate,frames",
    [
        ("30000/1001", 300),
        ("30000/1001", 600),
        ("60000/1001", 600),
        ("24000/1001", 240),
    ],
)
def test_fractional_rate_tail_reuses_a_visible_frame(tmp_path, rate, frames):
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg needed for synthetic media")
    path = tmp_path / "fractional.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=s=64x48:r={rate}",
            "-frames:v",
            str(frames),
            "-c:v",
            "mpeg4",
            str(path),
        ],
        check=True,
    )
    duration, _ = media.probe(path)
    start = int(duration)
    assert 0 < duration - start < 0.03
    assert not list(media.sample(path, start, duration))
    last_image = list(media.sample(path, start - 0.05, duration, fps=120))[-1][1]
    seen = []

    class Capture(Ops):
        def caption(self, batch, speech):
            seen.append(batch)
            return super().caption(batch, speech)

    lib = library(tmp_path)
    plan = lib.preview(path)
    op = Capture()
    collection = lib.load(path, op)
    assert seen[-1] == [(start, last_image)]
    assert len(seen) == plan["pending"] == start // 10 + 1
    tail = collection.context["caption_10s"][-1]
    assert (tail["t0"], tail["t1"]) == (start, duration)
    assert not collection.frames(start, duration)
    assert lib.preview(path)["pending"] == 0
    dest = tmp_path / "archive"
    collection.save(dest)
    assert lib.load_memory(dest).context == collection.context
    assert all(
        r["t1"] <= start
        for r in lib.load_memory(dest, query_time=start).context["caption_10s"]
    )


def test_reopen_identity_and_authority(video, tmp_path):
    lib = library(tmp_path)
    assert lib.preview(video)["pending"] == 1
    assert not (tmp_path / "cache").exists()
    op = Ops()
    a = lib.load(video, op)
    assert op.calls == {"caption": 1}
    assert library(tmp_path).preview(video)["pending"] == 0
    b = library(tmp_path).load(video, op)
    assert op.calls["caption"] == 1
    assert b.read(0, 1) == a.search("CLIP")
    b.context["asr"].append({})
    assert not b.context["asr"]
    out = tmp_path / "export"
    a.save(out)
    assert [p.name for p in out.iterdir()] == ["collection.json"]
    assert str(tmp_path) not in (out / "collection.json").read_text()
    reopened = lib.load_memory(out)
    assert reopened.context == a.context
    with pytest.raises(FileNotFoundError):
        reopened.frames(0, 2)
    sid = a.context["sources"][0]["id"]
    rebound = lib.load_memory(out, sources={sid: video})
    assert rebound.frames(0, 1)[0].source == sid
    other = tmp_path / video.name
    shutil.copy(video, other)
    both = b.add(other, op)
    assert op.calls["caption"] == 1
    ids = [s["id"] for s in both.context["sources"]]
    assert len(set(ids)) == 2
    with pytest.raises(ValueError):
        both.frames(0, 1)
    assert both.frames(0, 1, source=ids[1])[0].source == ids[1]
    other.write_bytes(b"replaced")
    with pytest.raises(ValueError):
        both.frames(0, 1, source=ids[1])


def test_legacy_cutoff_and_damage(memory, video, tmp_path):
    lib = library(tmp_path)
    a = lib.load_memory(memory.memory_dir, video_id="synthetic", query_time=2)
    assert not a.search("square")
    assert len(a.search("bell")) == 1
    assert all(x.time < 2 for x in a.frames(0, 4))
    assert not a.frames(2, 3)
    video.unlink()
    assert a.search("bell")
    with pytest.raises(FileNotFoundError):
        a.frames(0, 1)
    p = memory.context_path("synthetic")
    bad = json.loads(p.read_text())
    bad["asr"] = [{}]
    p.write_text(json.dumps(bad))
    with pytest.raises(ValueError):
        lib.load_memory(memory.memory_dir, video_id="synthetic")


def _clip(tmp_path, name, duration, *, audio=None, rate=1):
    import subprocess

    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg needed for synthetic media")
    path = tmp_path / name
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"testsrc2=s=64x48:r={rate}:d={duration}",
    ]
    if audio:
        args.extend(["-f", "lavfi", "-i", audio, "-c:a", "pcm_s16le"])
    subprocess.run([*args, "-c:v", "mpeg4", str(path)], check=True)
    return path


def test_continuous_boundaries_and_cap(tmp_path):
    a = _clip(tmp_path, "a.mp4", 60)
    b = _clip(tmp_path, "b.mp4", 60)
    op = Ops()
    c = library(tmp_path).load([a, b], op, timeline="continuous")
    frames = c.frames(55, 65)
    assert [f.time for f in frames] == list(range(55, 65))
    assert {(f.start, f.end) for f in frames} == {(55, 60), (0, 5)}
    assert [f.local_time for f in frames[5:]] == list(range(5))
    long = c.frames(0, 120)
    assert len(long) == 64 and long[0].time == 0 and long[-1].time == 119
    assert not c.frames(120, 121)
    assert c.read(55, 65)


def test_append_65_to_75_minutes(tmp_path):
    # Real, sparse clips: a marked frame at the start of each window.
    a = _clip(tmp_path, "long.mp4", 3900, rate="1/10")
    b = _clip(tmp_path, "tail.mp4", 600, rate="1/10")
    lib = library(tmp_path, n=4)
    op = Ops()
    first = lib.load(a, op, timeline="continuous")
    assert op.calls["caption"] == 390
    assert op.calls["caption_1h"] == 2
    old = first.context["caption_1h"][0]
    op = Ops()
    full = first.add(b, op)
    assert op.calls["caption"] == 60
    assert op.calls["caption_1h"] == 1
    assert full.context["caption_1h"][0] == old
    assert full.context["caption_1h"][1]["t0"] == 3600
    assert full.context["caption_1h"][1]["t1"] == 4500
    op = Ops()
    rebuilt = lib.load([a, b], op, timeline="continuous")
    assert rebuilt.context == full.context and op.calls["caption"] == 0


def test_real_dates_gaps_dst_and_insert(tmp_path):
    a = _clip(tmp_path, "a.mp4", 4)
    b = _clip(tmp_path, "b.mp4", 4)
    c = _clip(tmp_path, "c.mp4", 4)
    lib = library(tmp_path)
    op = Ops()
    first = lib.load(
        [
            {"path": b, "start": "2025-03-09T03:00:04-04:00"},
            {"path": a, "start": "2025-03-09T01:59:56-05:00"},
        ],
        op,
        timezone="America/New_York",
    )
    s = first.context["sources"]
    assert s[0]["t0"] == 7196 and s[1]["t0"] == 7204
    assert not first.frames(7200, 7204)
    assert not first.read(7200, 7204)
    before = op.calls.copy()
    for start in ("2025-03-09T02:10:00", "2025-03-09T03:00:06-04:00", None):
        with pytest.raises(ValueError):
            first.add(c, op, start=start)
    assert op.calls == before
    extended = first.add(c, op, start="2025-03-08T23:59:57-05:00")
    assert extended.context["sources"][0]["t0"] == -3
    assert extended.context["caption_10s"][0]["date"] == "2025-03-08"
    assert extended.context["sources"][1:] == s
    assert extended.frames(7196, 7197)[0].source == s[0]["id"]


def test_subtitles_asr_settings_and_invalidation(tmp_path):
    p = _clip(tmp_path, "clip.mov", 25, audio="sine=duration=25")
    lib = library(tmp_path)
    op = Ops()
    first = lib.load(p, op)
    assert len(first.context["asr"]) == op.calls["asr"] == 3
    assert op.calls["caption"] == 3
    assert not lib.preview(p)["needs_asr"]
    changed = Ops()
    library(tmp_path, "second").load(p, changed)
    assert changed.calls["asr"] == 0 and changed.calls["caption"] == 3
    p.with_suffix(".vtt").write_text("WEBVTT\n\n00:02.000 --> 00:04.000\nBeta")
    p.with_suffix(".srt").write_text("1\n00:00:01,200 --> 00:00:02,100\nAlpha\n")
    op = Ops()
    sub = lib.load(p, op, asr=False)
    assert sub.search("alpha") and not sub.search("beta") and not op.calls["asr"]
    op = Ops()
    p.with_suffix(".srt").write_text("1\n00:00:01,200 --> 00:00:02,100\nEdited\n")
    lib.load(p, op, asr=False)
    assert op.calls["caption"] == 1
    custom = lib.load(p, Ops(), fps=0.5, window_size=20)
    assert "caption_20s" in custom.context and "caption_10s" not in custom.context
    assert custom.context["video"]["layers"]["caption_1h"]["status"] == "skipped"
    p.with_suffix(".srt").write_text("bad")
    with pytest.raises(ValueError):
        lib.load(p, Ops())


def test_audio_tail_silence(tmp_path):
    p = _clip(tmp_path, "short.mov", 25, audio="sine=duration=5")
    op = Ops()
    collection = library(tmp_path).load(p, op)
    assert op.calls["asr"] == 1
    assert len(collection.context["asr"]) == 1
    assert not any("voice" in x["text"] for x in collection.context["caption_10s"][1:])


def test_resume_and_isolated_delete(tmp_path):
    a = _clip(tmp_path, "one.mp4", 6)
    b = _clip(tmp_path, "long.mp4", 35)
    lib = library(tmp_path)
    old = lib.load(a, Ops())
    op = Ops()
    op.fail = 2
    with pytest.raises(RuntimeError, match="limit"):
        old.add(b, op)
    assert len(old.context["sources"]) == 1
    retry = Ops()
    both = old.add(b, retry)
    assert retry.calls["caption"] == 3
    lib.delete(both)
    assert a.exists() and b.exists()
    assert lib.preview(a)["pending"] == 0
    assert lib.preview(b)["pending"] == 4
    with pytest.raises(ValueError):
        lib.delete(both)
    rebuilt = lib.load(a, Ops(), rebuild=True)
    with pytest.raises(ValueError):
        lib.delete(old)
    lib.delete(rebuilt)
    assert lib.preview(a)["pending"] == 1


def test_legacy_link_and_export_does_not_follow(memory, video, tmp_path):
    moved = tmp_path / "outside.mp4"
    video.rename(moved)
    video.symlink_to(moved)
    lib = library(tmp_path)
    view = lib.load_memory(memory.memory_dir)
    assert view.search("bell")
    with pytest.raises(FileNotFoundError):
        view.frames(0, 1)
    bound = lib.load_memory(memory.memory_dir, sources={"clip0": moved})
    assert bound.frames(0, 1)
    export = tmp_path / "snapshot"
    bound.save(export)
    with pytest.raises(ValueError):
        lib.delete(bound)
    assert video.is_symlink() and moved.exists()
    assert lib.load_memory(export).search("bell")


def test_resume_after_export_and_directory_order(tmp_path):
    files = tmp_path / "clips"
    files.mkdir()
    b = _clip(files, "clip10.mp4", 7)
    a = _clip(files, "clip2.mp4", 5)
    lib = library(tmp_path)
    group = lib.load(files, Ops())
    assert [x["name"] for x in group.context["sources"]] == [a.name, b.name]
    out = tmp_path / "out"
    group.save(out)
    c = _clip(files, "clip20.mp4", 8)
    op = Ops()
    grown = lib.load_memory(out).add(c, op)
    assert op.calls["caption"] == 1
    assert len(grown.context["sources"]) == 3


def test_rebuild_failure_preserves_last_complete_snapshot(tmp_path):
    a = _clip(tmp_path, "clip.mp4", 24)
    lib = library(tmp_path)
    first = lib.load(a, Ops())
    op = Ops()
    op.fail = 2
    with pytest.raises(RuntimeError):
        lib.load(a, op, rebuild=True)
    assert lib.load(a, Ops()).context == first.context
    op = Ops()
    lib.load(a, op, rebuild=True)
    assert op.calls["caption"] == 2


def _concurrent_load(tmp_path, file):
    op = Ops()
    library(tmp_path).load(file, op)
    return op.calls["caption"]


def test_multiprocess_build_once(tmp_path):
    from concurrent.futures import ProcessPoolExecutor
    from multiprocessing import get_context

    file = _clip(tmp_path, "build.mp4", 35)
    with ProcessPoolExecutor(2, mp_context=get_context("spawn")) as pool:
        jobs = [pool.submit(_concurrent_load, tmp_path, file) for _ in range(2)]
        assert sorted(f.result(timeout=15) for f in jobs) == [0, 4]


def test_cache_corruption_and_damaged_ancestor(tmp_path):
    import sqlite3

    a = _clip(tmp_path, "same.mp4", 39)
    lib = library(tmp_path)
    first = lib.load(a, Ops())
    uid = first.context["caption_10s"][0]["unit"]
    with sqlite3.connect(tmp_path / "cache" / "pmm-v2" / "cache.sqlite3") as db:
        db.execute("UPDATE units SET value='broken' WHERE uid=?", (uid,))
    assert lib.preview(a)["pending"] == 1
    op = Ops()
    lib.load(a, op)
    assert op.calls["caption"] == 1
    assert op.calls["caption_30s"] == 1
    assert op.calls["caption_3min"] == 1


def test_move_copy_replace_and_hot_stamp(tmp_path, video, monkeypatch):
    from pmm_video import cache

    lib = library(tmp_path)
    first = lib.load(video, Ops())
    sid = first.context["sources"][0]["id"]
    with monkeypatch.context() as mp:
        mp.setattr(cache, "verify", lambda *_: pytest.fail("full scan on a warm load"))
        assert not lib.preview(video)["pending"]
    video.touch()
    assert not lib.preview(video)["pending"]
    moved = video.rename(tmp_path / "new.mp4")
    assert lib.load(moved, Ops()).context["sources"][0]["id"] == sid
    shutil.copy(moved, video)
    copied = lib.load(video, Ops())
    assert copied.context["sources"][0]["id"] != sid
    _clip(tmp_path, "short.mp4", 3).replace(video)
    assert lib.preview(video)["pending"] == 1
    with pytest.raises(ValueError):
        copied.frames(0, 1)


@pytest.mark.parametrize("missing", [{"caption_10s"}, {"caption_1h"}, set()])
def test_legacy_coverage_and_temporal_filter(memory, video, tmp_path, missing):
    lib = library(tmp_path)
    p = memory.context_path("synthetic")
    data = json.loads(p.read_text())
    for layer in (
        "asr",
        "caption_10s",
        "caption_30s",
        "caption_3min",
        "caption_10min",
        "caption_1h",
    ):
        data[layer] = [{"t0": 0, "t1": 1, "text": "past"}, {"t0": 0, "t1": 4, "text": "future"}]
    for layer in missing:
        data.pop(layer)
    data["caption_3min"] = []
    p.write_text(json.dumps(data))
    a = lib.load_memory(memory.memory_dir, query_time=2)
    assert not a.search("future")
    assert all(row["text"] == "past" for row in a.read(0, 4))
    assert all(row["text"] == "past" for row in a.search("past"))
    assert "future" not in json.dumps(a.context)
    assert all(f.time < 2 for f in a.frames(0, 4))
    assert a.context["video"]["layers"]["caption_3min"]["status"] == "empty"
    assert all(a.context["video"]["layers"][k]["status"] == "absent" for k in missing)
    assert not (tmp_path / "cache").exists()


def test_silence_disables_audio_and_export_drops_unsafe_inputs(tmp_path):
    lib = library(tmp_path)
    clip = _clip(tmp_path, "still.mov", 7, audio="anullsrc=d=7")
    assert not lib.preview(clip)["needs_asr"]
    op = Ops()
    first = lib.load(clip, op)
    assert op.calls["asr"] == 0
    out = tmp_path / "out"
    first.save(out)
    f = out / "collection.json"
    obj = json.loads(f.read_text())
    del obj["context"]["caption_10s"]
    f.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        lib.load_memory(out)


def test_mixed_input_and_unsafe_bindings_are_rejected_before_spend(tmp_path, video):
    lib = library(tmp_path)
    op = Ops()
    for inp in (
        [video, video],
        [video, {"path": video, "start": "2026-01-01"}],
        [{"path": video, "start": "2026-01-01"}],
    ):
        with pytest.raises(ValueError):
            lib.load(inp, op)
    assert not op.calls
    collection = lib.load(video, op)
    export = tmp_path / "export"
    collection.save(export)
    sid = collection.context["sources"][0]["id"]
    another = _clip(tmp_path, "different.mp4", 8)
    with pytest.raises(ValueError):
        lib.load_memory(export, sources={sid: another})


def test_legacy_overlapping_and_nested_clips_remain_readable(tmp_path):
    """Read historical clip timing as published, without normalizing its overlap."""
    root = tmp_path / "legacy"
    folder = root / "contexts"
    folder.mkdir(parents=True)
    clips = [
        {"path": "base.mp4", "t0": 0, "t1": 40},
        {"path": "nested.mp4", "t0": 10, "t1": 20},
        {"path": "overlap.mp4", "t0": 18, "t1": 34},
    ]
    (folder / "history.clips.json").write_text(json.dumps(clips))
    (folder / "history.json").write_text(
        json.dumps(
            {
                "video": {"video_id": "history"},
                "caption_30s": [
                    {"t0": 17, "t1": 21, "text": "many"},
                    {"t0": 36, "t1": 40, "text": "last"},
                ],
            }
        )
    )
    lib = Library(tmp_path / "cache", writer_id="w", asr_id="a", max_concurrency=1)
    saved = lib.load_memory(root)
    assert saved.context["video"]["duration_s"] == 40
    assert saved.read(18, 19)[0]["sources"] == ["clip0", "clip1", "clip2"]
    assert saved.read(37, 38, source="clip0")[0]["text"] == "last"
    assert not saved.read(36, 38, source="clip1")
    limited = lib.load_memory(root, query_time=22)
    assert not limited.search("last")
    assert all(s["t1"] <= 22 for s in limited.context["sources"])


def test_cutoff_hides_caption_and_summary_with_later_speech(tmp_path):
    # The earlier window is still visible because it never received the cue.
    file = _clip(tmp_path, "future.mp4", 34)
    file.with_suffix(".srt").write_text("1\n00:00:29,000 --> 00:00:33,000\nAFTER_CUTOFF\n")
    lib = library(tmp_path)
    coll = lib.load(file, Ops())
    out = tmp_path / "out"
    coll.save(out)
    assert coll.search("AFTER_CUTOFF")
    limited = lib.load_memory(out, query_time=30)
    assert not limited.search("AFTER_CUTOFF")
    assert limited.context["video"]["layers"]["asr"]["status"] == "empty"
    assert [r["t0"] for r in limited.context["caption_10s"]] == [0, 10, 20]
    assert len(limited.context["caption_30s"]) == 1
    assert not limited.context["caption_3min"]
    assert lib.load_memory(out, query_time=33).search("AFTER_CUTOFF")


def _memory_with_stub_frames(tmp_path, monkeypatch, *, duration, audio=False):
    path = tmp_path / "synthetic.mp4"
    path.write_bytes(b"Synthetic version marker")
    monkeypatch.setattr(media, "probe", lambda _: (duration, audio))
    monkeypatch.setattr(media, "sample", lambda _, start, end, **kw: [(start, b"frame")])
    return path, library(tmp_path)


def test_sidecar_cue_reaches_only_the_first_window_covering_its_end(tmp_path, monkeypatch):
    path, lib = _memory_with_stub_frames(tmp_path, monkeypatch, duration=18)
    path.with_suffix(".srt").write_text("1\n00:00:05,000 --> 00:00:09,000\nCROSSING_CUE\n")
    coll = lib.load(path, Ops(), window_size=6)
    assert [row["t0"] for row in coll.context["caption_6s"] if "CROSSING_CUE" in row["text"]] == [6]
    exp = tmp_path / "export"
    coll.save(exp)
    cutoff = lib.load_memory(exp, query_time=6)
    assert len(cutoff.context["caption_6s"]) == 1
    assert not cutoff.search("CROSSING_CUE")
    path.with_suffix(".srt").write_text("1\n00:00:05,000 --> 00:00:09,000\nUPDATED_CUE\n")
    op = Ops()
    updated = lib.load(path, op, window_size=6)
    assert op.calls["caption"] == 1
    assert updated.context["caption_6s"][0] == coll.context["caption_6s"][0]


def test_asr_chunk_reaches_only_the_first_window_covering_its_end(tmp_path, monkeypatch):
    path, lib = _memory_with_stub_frames(tmp_path, monkeypatch, duration=22, audio=True)
    monkeypatch.setattr(media, "audio_windows", lambda _, size: [b"\x00" * 44 + b"\x01"] * 3)
    op = Ops()
    coll = lib.load(path, op, window_size=6)
    assert op.calls["asr"] == 3
    assert [row["t0"] for row in coll.context["caption_6s"] if "voice" in row["text"]] == [6, 18]
    exp = tmp_path / "export"
    coll.save(exp)
    cutoff = lib.load_memory(exp, query_time=6)
    assert len(cutoff.context["caption_6s"]) == 1
    assert not cutoff.search("voice")


def test_ambiguous_tail_cue_in_old_sdk_exports_cannot_cross_cutoff(tmp_path, monkeypatch):
    path, lib = _memory_with_stub_frames(tmp_path, monkeypatch, duration=10)
    path.with_suffix(".srt").write_text("1\n00:00:09,000 --> 00:00:10,000\nTAIL_CUE\n")
    coll = lib.load(path, Ops())
    exp = tmp_path / "new"
    coll.save(exp)
    # Without speech_bounds, a 9–10 s cue could be the visible part of a
    # 9–12 s cue clipped at the recording boundary.
    body = json.loads((exp / "collection.json").read_text())
    body["context"]["sources"][0].pop("speech_bounds", None)
    old = tmp_path / "old"
    old.mkdir()
    (old / "collection.json").write_text(json.dumps(body))
    assert lib.load_memory(old).search("TAIL_CUE")
    verified = lib.load_memory(exp, query_time=10)
    assert verified.search("TAIL_CUE")
    limited = tmp_path / "new-limited"
    verified.save(limited)
    assert lib.load_memory(limited, query_time=11).context == verified.context
    assert not lib.load_memory(old, query_time=10).search("TAIL_CUE")
    assert not lib.load_memory(old, query_time=20).search("TAIL_CUE")

    body["context"]["video"]["now_s"] = 10
    body["readonly"] = True
    old_limited = tmp_path / "old-limited"
    old_limited.mkdir()
    (old_limited / "collection.json").write_text(json.dumps(body))
    assert not lib.load_memory(old_limited).search("TAIL_CUE")
    combined = tmp_path / "combined"
    combined.mkdir()
    (combined / "collection.json").write_text(
        json.dumps({"format": "pmm.combined.1", "timelines": [{"id": "event", "memory": body}]})
    )
    assert not lib.load_memory(combined).search("TAIL_CUE")


def test_cutoff_round_trip_preserves_an_old_cue_verified_before_the_file_end(
    tmp_path, monkeypatch
):
    path, lib = _memory_with_stub_frames(tmp_path, monkeypatch, duration=12)
    path.with_suffix(".srt").write_text("1\n00:00:09,000 --> 00:00:10,000\nKNOWN_END\n")
    coll = lib.load(path, Ops())
    old = tmp_path / "old"
    coll.save(old)
    data = old / "collection.json"
    body = json.loads(data.read_text())
    body["context"]["sources"][0].pop("speech_bounds")
    data.write_text(json.dumps(body))

    cutoff = lib.load_memory(old, query_time=10)
    assert cutoff.search("KNOWN_END")
    out = tmp_path / "cutoff"
    cutoff.save(out)
    assert lib.load_memory(out).context == cutoff.context
    assert not lib.load_memory(out, query_time=9.5).search("KNOWN_END")


def test_shared_rebuild_then_delete_retains_unrelated_collection(tmp_path):
    a = _clip(tmp_path, "a.mp4", 4)
    b = _clip(tmp_path, "b.mp4", 6)
    lib = library(tmp_path)
    lib.load(a, Ops())
    pair = lib.load([a, b], Ops())
    rebuilt = lib.load(a, Ops(), rebuild=True)
    assert rebuilt.context["caption_10s"][0]["unit"] != pair.context["caption_10s"][0]["unit"]
    assert lib.load([a, b], Ops()).context == pair.context
    lib.delete(rebuilt)
    assert lib.preview([a, b])["pending"] == 0
    op = Ops()
    reopened = lib.load([a, b], op)
    assert not op.calls["caption"] and reopened.context == pair.context
    lib.delete(reopened)
    assert lib.preview([a, b])["pending"] == 2


def test_independent_summary_is_stable_across_batch_and_append(tmp_path):
    a = _clip(tmp_path, "short.mp4", 4)
    b = _clip(tmp_path, "long.mp4", 21)
    lib = library(tmp_path)
    base = lib.load(a, Ops())
    op = Ops()
    both = base.add(b, op)
    assert op.calls["caption_30s"] == 1
    assert len(both.context["caption_30s"]) == 1
    assert both.context["caption_30s"][0]["source"] == both.context["sources"][1]["id"]
    assert lib.load([a, b], Ops()).context == both.context
    assert lib.preview([b, a])["summaries"]["pending"] == 0


def test_unknown_writer_export_readable_but_no_mixed_append(tmp_path):
    a = _clip(tmp_path, "first.mp4", 4)
    b = _clip(tmp_path, "second.mp4", 6)
    lib = library(tmp_path)
    export = tmp_path / "m"
    original = lib.load(a, Ops())
    original.save(export)
    op = Ops()
    with pytest.raises(ValueError):
        library(tmp_path, "other").load_memory(export).add(b, op)
    assert not op.calls
    f = export / "collection.json"
    data = json.loads(f.read_text())
    data.pop("builder", None)
    f.write_text(json.dumps(data))
    sid = original.context["sources"][0]["id"]
    old = lib.load_memory(export, sources={sid: a})
    assert old.read(0, 1) and old.frames(0, 1)
    with pytest.raises(ValueError):
        old.add(b, op)
    assert not op.calls


def test_append_refuses_replaced_prior_binding_before_sending(tmp_path):
    a = _clip(tmp_path, "first.mp4", 4)
    b = _clip(tmp_path, "second.mp4", 6)
    lib = library(tmp_path)
    old = lib.load(a, Ops())
    _clip(tmp_path, "replacement.mp4", 3).replace(a)
    op = Ops()
    with pytest.raises(ValueError, match="changed"):
        old.add(b, op)
    assert not op.calls


def test_import_rejects_disjoint_caption_source(tmp_path):
    a = _clip(tmp_path, "first.mp4", 4)
    b = _clip(tmp_path, "second.mp4", 6)
    lib = library(tmp_path)
    coll = lib.load([a, b], Ops(), timeline="continuous")
    coll.save(tmp_path / "m")
    source = tmp_path / "m/collection.json"
    data = json.loads(source.read_text())
    sid = coll.context["sources"][1]["id"]
    data["context"]["caption_10s"][0].update(source=sid, sources=[sid])
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        lib.load_memory(tmp_path / "m")


def test_preview_flags_duplicate_uncertainty_without_reading_every_byte(tmp_path, monkeypatch):
    from pmm_video import cache

    a = _clip(tmp_path, "a.mp4", 21)
    b = tmp_path / "b.mp4"
    shutil.copy(a, b)
    lib = library(tmp_path)
    with monkeypatch.context() as guard:
        guard.setattr(cache, "verify", lambda *_: pytest.fail("cold preview should not hash"))
        plan = lib.preview([a, b])
    assert plan["unknowns"] and plan["pending"] == 6
    op = Ops()
    lib.load([a, b], op)
    assert op.calls["caption"] == 3


def test_subtitle_edit_between_load_and_append_requires_reload(tmp_path):
    a = _clip(tmp_path, "a.mp4", 4)
    b = _clip(tmp_path, "b.mp4", 5)
    sub = a.with_suffix(".srt")
    cue = "1\n00:00:00,000 --> 00:00:01,000\n"
    sub.write_text(cue + "original")
    lib = library(tmp_path)
    coll = lib.load(a, Ops())
    sub.write_text(cue + "edited")
    op = Ops()
    with pytest.raises(ValueError, match="ubtitle"):
        coll.add(b, op)
    assert not op.calls
    assert lib.load([a, b], op).search("edited")


def test_empty_transcript_dependency_survives_append_and_delete(tmp_path):
    class Empty(Ops):
        def transcribe(self, wav):
            self.calls["asr"] += 1
            return ""

    a = _clip(tmp_path, "a.mov", 4, audio="sine=duration=4")
    b = _clip(tmp_path, "b.mp4", 5)
    lib = library(tmp_path)
    first = lib.load(a, Empty())
    pair = first.add(b, Empty())
    lib.delete(first)
    op = Empty()
    assert lib.load([a, b], op).context == pair.context
    assert not op.calls["asr"]


def test_append_to_export_with_an_empty_cache_preserves_closed_summaries(tmp_path):
    a = _clip(tmp_path, "a.mp4", 30)
    b = _clip(tmp_path, "b.mp4", 4)
    base = library(tmp_path).load(a, Ops(), timeline="continuous")
    export = tmp_path / "out"
    base.save(export)
    elsewhere = library(tmp_path / "different")
    op = Ops()
    pair = elsewhere.load_memory(export).add(b, op)
    assert pair.context["caption_30s"][0] == base.context["caption_30s"][0]
    assert op.calls["caption"] == 1 and op.calls["caption_30s"] == 1
    assert op.calls["caption_3min"] == 1


@pytest.mark.parametrize("limit", [1, 64])
@pytest.mark.parametrize("problem", ["unbound", "missing", "changed", "swap"])
def test_every_binding_is_checked_before_sampling(tmp_path, monkeypatch, limit, problem):
    from pmm_video import library as impl
    from pmm_video import media

    a = _clip(tmp_path, "first.mp4", 5)
    b = _clip(tmp_path, "second.mp4", 6)
    replacement = _clip(tmp_path, "swap.mp4", 7)
    lib = library(tmp_path)
    pair = lib.load([a, b], Ops(), timeline="continuous")
    if problem == "unbound":
        pair.save(tmp_path / "out")
        sid = pair.context["sources"][0]["id"]
        pair = lib.load_memory(tmp_path / "out", sources={sid: a})
    elif problem == "missing":
        b.unlink()
    elif problem == "changed":
        replacement.replace(b)
    else:
        original = impl.stamp

        def swap(path):
            result = original(path)
            if path == b and replacement.exists():
                replacement.replace(b)
            return result

        monkeypatch.setattr(impl, "stamp", swap)
    monkeypatch.setattr(media, "sample", lambda *args, **kw: pytest.fail("early decode"))
    with pytest.raises((ValueError, FileNotFoundError)):
        pair.frames(4, 7, limit=limit)


def test_rebuild_progress_and_ownership_use_config_and_origin(tmp_path):
    lib = library(tmp_path)
    a = _clip(tmp_path, "a.mp4", 24)
    b = _clip(tmp_path, "b.mp4", 6)
    op = Ops()
    op.fail = 2
    with pytest.raises(RuntimeError):
        lib.load(a, op, rebuild=True)
    assert lib.preview(a, rebuild=True)["pending"] == 2
    library(tmp_path, "new-writer").load(a, Ops(), rebuild=True)
    lib.load(a, Ops(), rebuild=True, fps=0.5)
    assert lib.preview(a, rebuild=True)["pending"] == 2
    t1 = {"path": a, "start": "2025-01-02T00:10:00+00:00"}
    t0 = {"path": b, "start": "2025-01-01T23:59:00+00:00"}
    late = lib.load([t1], Ops()).add(t0, Ops())
    cold = lib.load([t0, t1], Ops())
    assert late._identity != cold._identity
    lib.delete(late)
    lib.delete(cold)


@pytest.mark.parametrize("stage", ["preflight", "progress", "caption", "summary"])
def test_sidecar_change_aborts_before_send_or_publish(tmp_path, stage):
    import sqlite3

    p = _clip(tmp_path, "recording.mp4", 15)
    cue = "1\n00:00:00,000 --> 00:00:01,000\n"
    sub = p.with_suffix(".srt")
    sub.write_text(cue + "initial")

    def change(when):
        if when == stage:
            sub.write_text(cue + "edited")

    class Edit(Ops):
        def preflight(self, **kw):
            super().preflight(**kw)
            change("preflight")

        def progress(self, message):
            change("progress")

        def caption(self, frames, speech):
            change("caption")
            return super().caption(frames, speech)

        def summarize(self, layer, rows):
            change("summary")
            return super().summarize(layer, rows)

    op = Edit()
    lib = library(tmp_path)
    with pytest.raises(ValueError, match="ubtitle"):
        lib.load(p, op)
    assert op.calls["caption"] == {"preflight": 0, "progress": 0, "caption": 1, "summary": 2}[stage]
    with sqlite3.connect(tmp_path / "cache" / "pmm-v2" / "cache.sqlite3") as db:
        assert db.execute("SELECT count(*) FROM snapshots").fetchone()[0] == 0
    assert lib.load(p, Ops()).search("edited")


def test_late_subtitle_suppresses_audio_dispatch(tmp_path):
    p = _clip(tmp_path, "speech.mov", 5, audio="sine=duration=5")

    class Edit(Ops):
        def preflight(self, **kw):
            p.with_suffix(".vtt").write_text("WEBVTT\n\n00:00.000 --> 00:02.000\nadded\n")

    op = Edit()
    with pytest.raises(ValueError, match="ubtitle"):
        library(tmp_path).load(p, op)
    assert not op.calls


def test_source_replaced_during_probe(tmp_path, monkeypatch):
    from pmm_video import media

    p = _clip(tmp_path, "first.mp4", 4)
    new = _clip(tmp_path, "replacement.mp4", 7)
    probe = media.probe

    def swap(path):
        result = probe(path)
        new.replace(p)
        return result

    monkeypatch.setattr(media, "probe", swap)
    op = Ops()
    with pytest.raises(ValueError):
        library(tmp_path).load(p, op)
    assert not op.calls


def test_invalid_cached_text_is_repaired(tmp_path):
    import sqlite3

    p = _clip(tmp_path, "first.mp4", 14)
    lib = library(tmp_path)
    lib.load(p, Ops())
    with sqlite3.connect(tmp_path / "cache" / "pmm-v2" / "cache.sqlite3") as db:
        for uid, value in db.execute("SELECT uid,value FROM units").fetchall():
            d = json.loads(value)
            d["text"] = "  "
            db.execute("UPDATE units SET value=? WHERE uid=?", (json.dumps(d), uid))
    assert lib.preview(p)["pending"] == 2
    op = Ops()
    lib.load(p, op)
    assert op.calls["caption"] == 2 and op.calls["caption_30s"] == 1


@pytest.mark.parametrize("mode", ["independent", "continuous", "realtime"])
def test_verify_export_clock_and_layer_descriptors(tmp_path, mode):
    a = _clip(tmp_path, "a.mp4", 10)
    b = _clip(tmp_path, "b.mp4", 6)
    source = [a, b]
    if mode == "realtime":
        source = [
            {"path": a, "start": "2025-01-01T00:00:00+00:00"},
            {"path": b, "start": "2025-01-01T00:00:10+00:00"},
        ]
    lib = library(tmp_path)
    c = lib.load(source, Ops(), timeline=mode)
    root = tmp_path / "export"
    c.save(root)
    path = root / "collection.json"
    valid = path.read_text()
    assert lib.load_memory(root).context == c.context
    bad = [
        lambda meta, s: meta.update(duration_s=20),
        lambda meta, s: meta.update(window_size=20),
        lambda meta, s: meta.update(fps=-1),
        lambda meta, s: meta.update(origin=1),
        lambda meta, s: meta["layers"]["caption_10s"].update(status="skipped"),
        lambda meta, s: meta["layers"]["caption_10s"].update(seconds=99),
        lambda meta, s: meta["layers"].pop("caption_10s"),
        lambda meta, s: s.update(date="1900-01-01"),
        lambda meta, s: s.update(timestamp=0),
        lambda meta, s: s.update(start="2025-01-01T00:00:20+00:00"),
    ]
    for change in bad:
        obj = json.loads(valid)
        change(obj["context"]["video"], obj["context"]["sources"][1])
        path.write_text(json.dumps(obj))
        with pytest.raises(ValueError):
            lib.load_memory(root)
    obj = json.loads(valid)
    ctx = obj["context"]
    s = ctx["sources"][1]
    delta = 1 if mode == "independent" else -1
    s["t0"] += delta
    s["t1"] += delta
    for layer in ctx["video"]["layers"]:
        for row in ctx.get(layer, []):
            if s["id"] in row["sources"]:
                row["t1"] += delta
                if row["source"] == s["id"]:
                    row["t0"] += delta
    path.write_text(json.dumps(obj))
    with pytest.raises(ValueError):
        lib.load_memory(root)
    path.write_text(valid)
    cut = lib.load_memory(root, query_time=3)
    cut.save(tmp_path / "cut")
    assert lib.load_memory(tmp_path / "cut").context == cut.context


def test_hits_expose_original_and_timeline_locations(tmp_path):
    a = _clip(tmp_path, "a.mp4", 10)
    b = _clip(tmp_path, "b.mp4", 5)
    c = library(tmp_path).load([a, b], Ops(), timeline="continuous")
    row = c.search("summary")[0]
    assert row in c.read(9, 11)
    loc = row["locations"]
    assert [
        (p["video"], p["start"], p["end"], p["timeline_start"], p["timeline_end"]) for p in loc
    ] == [("a.mp4", 0, 10, 0, 10), ("b.mp4", 0, 5, 10, 15)]
    assert all(p["version"] and p["source"] == s for p, s in zip(loc, row["sources"], strict=True))
    loc[0].clear()
    assert c.search("summary") == [row for row in c.read(9, 11) if row["layer"] == "caption_30s"]


def test_simultaneous_exports_do_not_overwrite_each_other(tmp_path, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier, BrokenBarrierError

    from pmm_video import library as impl

    lib = library(tmp_path)
    first = lib.load(_clip(tmp_path, "a.mp4", 6), Ops())
    second = lib.load(_clip(tmp_path, "b.mp4", 9), Ops())
    out = tmp_path / "archive"
    out.mkdir()
    barrier = Barrier(2)
    write = impl._write_json

    def block(*args):
        try:
            barrier.wait(timeout=0.4)
        except BrokenBarrierError:
            pass
        write(*args)

    monkeypatch.setattr(impl, "_write_json", block)

    def save(c):
        try:
            c.save(out)
            return c
        except (ValueError, FileExistsError):
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        saved = [c for c in pool.map(save, [first, second]) if c is not None]
    assert len(saved) == 1
    assert lib.load_memory(out).context == saved[0].context


def test_realtime_midnight_transition_round_trip(tmp_path):
    video = _clip(tmp_path, "transition.mp4", 4)
    lib = library(tmp_path)
    coll = lib.load(
        [{"path": video, "start": "2018-11-04T10:30:00-02:00"}],
        Ops(),
        timezone="America/Sao_Paulo",
    )
    coll.save(tmp_path / "export")
    assert lib.load_memory(tmp_path / "export").context == coll.context


def test_realtime_location_does_not_claim_missing_time(tmp_path):
    a = _clip(tmp_path, "first.mp4", 4)
    b = _clip(tmp_path, "second.mp4", 5)
    coll = library(tmp_path).load(
        [
            {"path": a, "start": "2025-01-02T00:00:01+00:00"},
            {"path": b, "start": "2025-01-02T00:00:10+00:00"},
        ],
        Ops(),
    )
    hit = coll.search("summary")[0]
    assert [(p["timeline"], p["timeline_start"], p["timeline_end"]) for p in hit["locations"]] == [
        ("realtime", 1, 5),
        ("realtime", 10, 15),
    ]
    assert coll.read(5, 10) == []


@pytest.mark.parametrize("rebuild", [True, False])
def test_resumption_keeps_separate_subtitle_inputs(tmp_path, rebuild):
    a = _clip(tmp_path, "clip.mp4", 24)
    sub = a.with_suffix(".srt")

    def write_subtitle(text):
        sub.write_text(
            f"1\n00:00:00,000 --> 00:00:10,000\n{text}\n\n"
            f"2\n00:00:10,000 --> 00:00:20,000\n{text}\n\n"
            f"3\n00:00:20,000 --> 00:00:24,000\n{text}\n"
        )

    lib = library(tmp_path)
    write_subtitle("first")
    op = Ops()
    op.fail = 2
    with pytest.raises(RuntimeError):
        lib.load(a, op, rebuild=rebuild)
    assert lib.preview(a, rebuild=rebuild)["pending"] == 2
    write_subtitle("second")
    lib.load(a, Ops(), rebuild=rebuild)
    write_subtitle("first")
    assert lib.preview(a, rebuild=rebuild)["pending"] == 2
    op = Ops()
    c = lib.load(a, op, rebuild=rebuild)
    assert op.calls["caption"] == 2 and c.search("first") and not c.search("second")


def test_resumption_reuses_unaffected_windows_of_a_long_cue(tmp_path, monkeypatch):
    path, lib = _memory_with_stub_frames(tmp_path, monkeypatch, duration=24)
    sub = path.with_suffix(".srt")
    cue = "1\n00:00:00,000 --> 00:00:24,000\n"
    sub.write_text(cue + "first")
    failed = Ops()
    failed.fail = 2
    with pytest.raises(RuntimeError, match="limit"):
        lib.load(path, failed)
    assert lib.preview(path)["pending"] == 2

    sub.write_text(cue + "second")
    lib.load(path, Ops())
    sub.write_text(cue + "first")
    assert lib.preview(path)["pending"] == 1
    resumed = Ops()
    done = lib.load(path, resumed)
    assert resumed.calls["caption"] == 1
    assert [row["t0"] for row in done.context["caption_10s"] if "first" in row["text"]] == [20]
