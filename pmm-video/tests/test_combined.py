"""One question over several clocks. Only the model responses are simulated."""

import json
import shutil

import pytest
from pmm_video import PMM, media
from pmm_video.cloud import Operations


@pytest.fixture
def agent(tmp_path, monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("Unexpected model request")

    monkeypatch.setattr(Operations, "_request", unexpected)
    monkeypatch.setattr(Operations, "_arequest", unexpected)
    monkeypatch.setattr(Operations, "caption", lambda *args: "A circle.")
    monkeypatch.setattr(Operations, "summarize", lambda *args: "Two circles.")
    return PMM(cache_dir=tmp_path / "cache", api_key="test-only")


@pytest.fixture
def second(tmp_path, video):
    return shutil.copy(video, tmp_path / video.name)


@pytest.fixture
def mixed(agent, video, second):
    joined = agent.load([video, second], timeline="continuous")
    return agent.combine(event=joined, other=agent.load(video))


def test_separate_clocks_and_locations(mixed, video):
    ctx = mixed.context
    assert mixed.usage["api_calls"] == 0
    assert ctx["video"]["timeline"] == "combined"
    assert [(t["id"], t["timeline"]) for t in ctx["timelines"]] == [
        ("event", "continuous"),
        ("other", "independent"),
    ]
    a, b, c = [s["id"] for s in ctx["sources"]]
    assert len({a, b, c}) == 3
    assert all(s["name"] == video.name for s in ctx["sources"])
    assert [r["source"] for r in ctx["caption_10s"]] == [a, b, c]
    (summary,) = ctx["caption_30s"]
    assert summary["source"] is None and summary["sources"] == [a, b]
    assert summary["timeline_id"] == "event"
    (hit,) = mixed.search("TWO")
    assert hit["time"] == [0, 8] and hit["timeline_id"] == "event"
    assert [(x["source"], x["start"], x["timeline_start"]) for x in hit["locations"]] == [
        (a, 0, 0),
        (b, 0, 4),
    ]
    assert all(x["version"] for x in hit["locations"])
    assert mixed.read(3, 5, source="event") == mixed.search("circle")[:3]
    assert mixed.read(0, 1, source="other") == mixed.read(0, 1, source=c)
    assert not mixed.read(0, 1, source=b)
    assert {r["timeline_id"] for r in mixed.search("circle")} == {"event", "other"}
    ctx["caption_10s"].clear()
    hit["sources"].clear()
    assert len(mixed.context["caption_10s"]) == 3
    assert mixed.search("two")[0]["sources"] == [a, b]


def test_crossing_and_filtered_frames(mixed):
    a, b, c = [s["id"] for s in mixed.context["sources"]]
    assert [(x.source, x.time, x.local_time) for x in mixed.frames(3, 5, source="event")] == [
        (a, 3, 3),
        (b, 4, 0),
    ]
    assert not mixed.frames(0, 1, source=b)
    assert mixed.frames(4, 5, source=b)[0].local_time == 0
    assert mixed.frames(0, 1, source="other")[0].source == c
    for source in (None, "absent", "event:", "other:absent", b.split(":")[1], []):
        for operation in (mixed.read, mixed.frames, mixed.see):
            with pytest.raises(ValueError):
                operation(0, 1, source=source)
    for source, lo, hi in ((a, 3, 5), ("event", 7, 9), ("other", 3, 5)):
        with pytest.raises(ValueError):
            mixed.see(lo, hi, source=source)


def test_independent_requires_exact_file(agent, video, second):
    pair = agent.load([video, second])
    mixed = agent.combine(pair=pair, extra=agent.load(video))
    with pytest.raises(ValueError, match="source"):
        mixed.read(0, 1, source="pair")
    with pytest.raises(ValueError, match="source"):
        mixed.frames(0, 1, source="pair")
    for s in mixed.context["sources"]:
        sid = s["id"]
        assert mixed.frames(0, 1, source=sid)[0].source == sid
        assert mixed.read(0, 1, source=sid)[0]["source"] == sid


def test_realtime_gaps(agent, video, second, monkeypatch):
    clock = agent.load(
        [
            {"path": video, "start": "2025-01-01T00:00:10+00:00"},
            {"path": second, "start": "2025-01-01T00:00:20+00:00"},
        ]
    )
    mixed = agent.combine(clock=clock, extra=agent.load(video))
    assert not mixed.frames(14, 20, source="clock")
    assert not mixed.read(14, 20, source="clock")
    with pytest.raises(ValueError):
        mixed.see(14, 20, source="clock")
    monkeypatch.setattr(Operations, "inspect", lambda _, frames, question: [t for t, _ in frames])
    assert mixed.see(13, 21, source="clock") == [13, 20]
    assert mixed.read(20, 21, source="clock")[0]["date"] == "2025-01-01"


def test_export_is_detached_and_binding_has_group_scope(
    mixed, tmp_path, agent, video, second, monkeypatch
):
    out = tmp_path / "export"
    mixed.save(out)
    with pytest.raises(ValueError):
        mixed.save(out)
    assert [p.name for p in out.iterdir()] == ["collection.json"]
    raw = (out / "collection.json").read_text()
    assert str(tmp_path) not in raw and "test-only" not in raw
    reopened = agent.load_memory(out)
    assert reopened.context == mixed.context
    assert reopened.search("circle") == mixed.search("circle")
    a, b, c = [s["id"] for s in mixed.context["sources"]]
    for sid in ("event", "unknown", a.split(":")[1]):
        with pytest.raises(ValueError):
            agent.load_memory(out, sources={sid: video})
    with pytest.raises(FileNotFoundError):
        reopened.frames(0, 1, source=c)
    partial = agent.load_memory(out, sources={a: video, c: video})
    assert partial.frames(0, 1, source=c)
    bound = agent.load_memory(out, sources={a: video, b: second})
    assert [f.source for f in bound.frames(3, 5, source="event")] == [a, b]
    with pytest.raises(FileNotFoundError):
        bound.frames(0, 1, source=c)
    monkeypatch.setattr(
        media, "sample", lambda *a, **kw: pytest.fail("Decoded before checking all bindings")
    )
    with pytest.raises(FileNotFoundError):
        partial.frames(3, 5, source="event", limit=1)
    with pytest.raises(FileNotFoundError):
        partial.see(3, 5, source="event")
    second.write_bytes(b"changed")
    with pytest.raises(ValueError):
        agent.load_memory(out, sources={b: second})
    with pytest.raises(ValueError):
        bound.frames(3, 5, source="event", limit=1)


def test_legacy_and_member_cutoffs(agent, memory, video, tmp_path):
    old = agent.load_memory(memory.memory_dir, query_time=2)
    export = tmp_path / "modern"
    clip = agent.load(video, window_size=2)
    clip.save(export)
    sid = clip.context["sources"][0]["id"]
    modern = agent.load_memory(export, query_time=2, sources={sid: video})
    mixed = agent.combine(旧=old, new=modern)
    assert not mixed.search("square")
    assert mixed.search("bell")[0]["locations"][0]["version"] is None
    for name in ("旧", "new"):
        assert not mixed.frames(2, 4, source=name)
        with pytest.raises(ValueError):
            mixed.see(1, 3, source=name)
    out = tmp_path / "mixed"
    mixed.save(out)
    restored = agent.load_memory(out, sources={"旧:clip0": video})
    assert restored.context == mixed.context
    assert restored.frames(1, 2, source="旧")[0].source == "旧:clip0"
    with pytest.raises(ValueError):
        restored.see(1, 3, source="旧")
    for options in ({"query_time": 4}, {"video_id": "旧"}, {"videos_dir": memory.videos_dir}):
        with pytest.raises(ValueError):
            agent.load_memory(out, **options)


def test_combining_reuses_snapshots_without_writing_or_borrowing_paths(agent, tmp_path, video):
    bound = agent.load(video)
    bound.save(tmp_path / "export")
    cache = tmp_path / "unused"
    other = PMM(cache_dir=cache, api_key="test-only")
    detached = other.load_memory(tmp_path / "export")
    mixed = other.combine(live=bound, saved=detached)
    assert len(mixed.search("circle")) == 2
    with pytest.raises(FileNotFoundError):
        mixed.frames(0, 1, source="saved")
    assert mixed.frames(0, 1, source="live")
    assert not cache.exists()


def test_readonly_snapshot_and_recombination(agent, video, second):
    original = agent.load([video], timeline="continuous")
    mixed = agent.combine(left=original, right=original)
    saved = mixed.context
    with pytest.raises(ValueError):
        mixed.add(second)
    with pytest.raises(ValueError):
        mixed.delete_cache()
    original.add(second)
    assert mixed.context == saved
    assert len(agent.combine(left=original, right=original).context["sources"]) == 4
    for invalid in (
        {},
        {"": original},
        {"a:b": original},
        {"../a": original},
        {"a": mixed},
        {"a": video},
    ):
        with pytest.raises(ValueError):
            agent.combine(**invalid)


def test_bad_exports(agent, mixed, tmp_path):
    out = tmp_path / "export"
    mixed.save(out)
    file = out / "collection.json"
    raw = file.read_text()
    for damage in ("empty", "duplicate", "unsafe", "nested", "timeline", "path"):
        body = json.loads(raw)
        members = body["timelines"]
        if damage == "empty":
            members.clear()
        elif damage == "duplicate":
            members[1]["id"] = members[0]["id"]
        elif damage == "unsafe":
            members[1]["id"] = "a:b"
        elif damage == "nested":
            members[0]["memory"] = json.loads(raw)
        elif damage == "timeline":
            members[0]["memory"]["context"]["sources"][0]["t1"] = 9
        else:
            members[0]["path"] = str(tmp_path)
        file.write_text(json.dumps(body))
        with pytest.raises(ValueError):
            agent.load_memory(out)


def test_isolated_question_compares_groups(mixed, monkeypatch):
    calls = []

    async def look(self, frames, question):
        calls.append([t for t, _ in frames])
        return "checked"

    async def root(self, role, messages):
        assert role == "root"
        return """```repl
rows = context["caption_10s"]
ids = [row["timeline_id"] for row in rows]
checks = see_batched([(3, 5, "first", ids[0]), (0, 1, "second", rows[2]["source"]), (0, 1, "ambiguous")])
answer["content"] = ",".join(ids + checks[:2])
answer["ready"] = True
```"""

    monkeypatch.setattr(Operations, "achat", root)
    monkeypatch.setattr(Operations, "ainspect", look)
    result = mixed.ask("Compare the two recordings.")
    assert result.answer == "event,event,other,checked,checked"
    assert sorted(calls) == [[0], [3, 4]]
    assert {r["source_id"] for r in result.references} == {
        s["id"] for s in mixed.context["sources"]
    }
    assert {r["timeline_id"] for r in result.references} == {"event", "other"}
    assert len(result.warnings) == 1
