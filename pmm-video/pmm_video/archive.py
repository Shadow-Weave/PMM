"""Read-only imports. An exported snapshot never grants file access."""

import json
import math
import re
from bisect import bisect_left, bisect_right
from itertools import accumulate
from pathlib import Path, PureWindowsPath

from . import combined, media
from .cache import stamp, verify
from .library import Collection
from .timeline import (
    LAYERS,
    arrange,
    day_origin,
    label,
    number,
    validate_settings,
    zone,
)


def _legacy_clock(value):
    day = int(value // 86400) + 1
    seconds = int(value % 86400)
    return f"DAY{day} {seconds // 3600:02d}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"


def _json(path):
    if path.is_symlink() or not path.is_file():
        raise ValueError("Missing or linked memory data.")
    return json.loads(path.read_bytes())


def _name(name):
    return (
        isinstance(name, str)
        and name not in ("", ".", "..")
        and "\0" not in name
        and Path(name).name == name
        and PureWindowsPath(name).name == name
    )


def _span(row):
    if not (
        isinstance(row, dict)
        and number(row.get("t0"))
        and number(row.get("t1"))
        and row["t0"] < row["t1"]
    ):
        raise ValueError("Invalid memory interval.")


def _legacy(root, video_id, videos_dir):
    contexts = root / "contexts"
    if contexts.is_symlink() or not contexts.is_dir():
        raise ValueError("No memory contexts.")
    if video_id is None:
        ids = [p.stem for p in contexts.glob("*.json") if not p.name.endswith(".clips.json")]
        if len(ids) != 1:
            raise ValueError("Specify video_id.")
        video_id = ids[0]
    if not _name(video_id):
        raise ValueError("Invalid video_id.")
    data = _json(contexts / f"{video_id}.json")
    clips = _json(contexts / f"{video_id}.clips.json")
    if not isinstance(data.get("video"), dict) or not isinstance(clips, list) or not clips:
        raise ValueError("Invalid legacy memory.")
    sources = []
    paths = {}
    videos = Path(videos_dir) if videos_dir else root / "videos"
    for n, clip in enumerate(clips):
        _span(clip)
        if clip["t0"] < 0 or (sources and clip["t0"] < sources[-1]["t0"]):
            raise ValueError("Invalid clip order.")
        relative = Path(clip["path"])
        if (
            relative.is_absolute()
            or not relative.parts
            or not all(_name(x) for x in relative.parts)
        ):
            raise ValueError("Unsafe clip name.")
        sid = f"clip{n}"
        sources.append(
            {
                "id": sid,
                "name": relative.name,
                "t0": clip["t0"],
                "t1": clip["t1"],
                "duration": clip["t1"] - clip["t0"],
            }
        )
        # An explicitly supplied video directory is a user-authorized source root.
        path = videos / relative
        if (
            (videos_dir or not videos.is_symlink())
            and path.resolve().is_relative_to(videos.resolve())
            and path.is_file()
        ):
            paths[sid] = (path.resolve(), stamp(path))
    # Legacy research recordings can overlap or nest. A prefix maximum permits
    # a logarithmic interval lookup without dropping a longer enclosing file.
    starts = [s["t0"] for s in sources]
    ends = list(accumulate((s["t1"] for s in sources), max))
    video = {
        "timeline": "legacy",
        "video_id": video_id,
        "duration_s": ends[-1],
        "layers": {},
    }
    ctx = {"video": video, "sources": sources}
    for layer in ["asr", "caption_10s", *LAYERS]:
        if layer not in data:
            video["layers"][layer] = {"status": "absent"}
            continue
        if type(data[layer]) is not list:
            raise ValueError("Invalid memory layer.")
        rows = ctx[layer] = []
        for row in data[layer]:
            _span(row)
            lo, hi = bisect_right(ends, row["t0"]), bisect_left(starts, row["t1"])
            ids = [s["id"] for s in sources[lo:hi] if s["t1"] > row["t0"]]
            if not ids:
                raise ValueError("A memory row has no matching clip.")
            rows.append(
                {
                    "t0": row["t0"],
                    "t1": row["t1"],
                    "text": row["text"],
                    "source": ids[0] if len(ids) == 1 else None,
                    "sources": ids,
                }
            )
        video["layers"][layer] = {"status": "available" if rows else "empty"}
    return {"format": "pmm.collection.2", "context": ctx, "versions": {}, "readonly": True}, paths


def _near(a, b):
    return number(a) and number(b) and math.isclose(a, b, abs_tol=1e-6, rel_tol=0)


def _geometry(body):
    """Reconstruct the clocks instead of trusting offsets supplied by an export."""
    ctx = body["context"]
    meta = ctx["video"]
    sources = ctx["sources"]
    mode = meta["timeline"]
    cutoff = meta.get("now_s")
    if cutoff is not None and (not number(cutoff) or not body.get("readonly")):
        raise ValueError("Invalid memory cutoff.")
    if not isinstance(sources, list) or not sources and cutoff is None:
        raise ValueError("No source recordings.")
    if set(body["versions"]) != {s["id"] for s in sources}:
        raise ValueError("Invalid source inventory.")
    if not _near(meta["duration_s"], sum(s["duration"] for s in sources)):
        raise ValueError("Inconsistent collection duration.")
    origin = meta["origin"]
    tzname = meta["timezone"]
    if mode == "realtime":
        tz = zone(tzname)
        if not tz or not number(origin):
            raise ValueError("Missing real-time origin or time zone.")
        if day_origin(origin, tz) != origin:
            raise ValueError("The time origin must be local midnight.")
        if cutoff is None and not any(
            number(s["timestamp"]) and day_origin(s["timestamp"], tz) == origin for s in sources
        ):
            raise ValueError("The time origin has no corresponding source.")
    elif origin is not None or tzname is not None:
        raise ValueError("Unexpected absolute clock.")
    expected = []
    for s in sources:
        if s["asr"] not in ("srt", "vtt", "no_audio", "disabled", "transcription"):
            raise ValueError("Invalid speech source.")
        if cutoff is not None and s["t1"] > cutoff:
            raise ValueError("Source beyond the saved cutoff.")
        if mode != "realtime" and (s["start"] is not None or "timestamp" in s or "date" in s):
            raise ValueError("Unexpected source clock.")
        if mode == "realtime" and not number(s["timestamp"]):
            raise ValueError("Invalid source timestamp.")
        expected.append({"id": s["id"], "start": s["start"], "duration": s["duration"]})
    arrange(expected, mode, tzname, origin)
    for actual, plan in zip(sources, expected, strict=True):
        if (
            any(actual[k] != plan[k] for k in ("id", "start"))
            or any(not _near(actual[k], plan[k]) for k in ("t0", "t1"))
            or (
                mode == "realtime"
                and (
                    not _near(actual["timestamp"], plan["timestamp"])
                    or actual["date"] != plan["date"]
                )
            )
        ):
            raise ValueError("Inconsistent source timeline.")


def _layers(body):
    ctx = body["context"]
    meta = ctx["video"]
    settings = body["settings"]
    validate_settings(**settings)
    validate_settings(meta["fps"], meta["window_size"], meta["asr"])
    if (
        any(meta[k] != v for k, v in settings.items())
        or meta["window_origin"] != "file_start"
        or meta["audio_window_s"] != 10
    ):
        raise ValueError("Inconsistent sampling settings.")
    size = settings["window_size"]
    fine = f"caption_{size}s"
    scales = {fine: size, **LAYERS}
    layers = meta["layers"]
    if set(layers) != {"asr", *scales} or set(ctx) - {"video", "sources", *layers}:
        raise ValueError("Invalid memory layer inventory.")
    for name, info in layers.items():
        if name in scales and info["seconds"] != scales[name]:
            raise ValueError("Inconsistent memory scale.")
        if name not in ctx:
            if name not in LAYERS or info["status"] != "skipped":
                raise ValueError("Missing required memory layer.")
        elif info["status"] != ("available" if ctx[name] else "empty"):
            raise ValueError("Corrupt memory layer.")
    if layers["asr"]["status"] != meta["asr_status"]:
        raise ValueError("Inconsistent transcript status.")
    if "now_s" not in meta:
        count = sum(math.ceil(s["duration"] / size) for s in ctx["sources"])
        if len(ctx[fine]) != count:
            raise ValueError("Incomplete caption layer.")


def _validate(body):
    if body.get("format") != "pmm.collection.2" or set(body) - {
        "format",
        "versions",
        "units",
        "settings",
        "builder",
        "readonly",
        "context",
    }:
        raise ValueError("Unknown memory format.")
    ctx = body["context"]
    meta = ctx["video"]
    if set(meta) - {
        "timeline",
        "video_id",
        "duration_s",
        "layers",
        "timezone",
        "origin",
        "fps",
        "window_size",
        "asr",
        "asr_status",
        "audio_window_s",
        "window_origin",
        "now_s",
        "now",
        "cutoff_verified",
    }:
        raise ValueError("Unknown memory metadata.")
    legacy = meta["timeline"] == "legacy"
    if meta["timeline"] not in ("independent", "continuous", "realtime", "legacy"):
        raise ValueError("Invalid memory timeline.")
    if legacy and (
        body.get("readonly") is not True
        or body["versions"]
        or any(k in body for k in ("settings", "units", "builder"))
    ):
        raise ValueError("Invalid legacy memory.")
    if "cutoff_verified" in meta and (
        legacy or meta["cutoff_verified"] is not True or meta.get("now_s") is None
    ):
        raise ValueError("Invalid saved cutoff policy.")
    if not legacy:
        if set(body["settings"]) != {"asr", "window_size", "fps"}:
            raise ValueError("Invalid construction settings.")
        if not isinstance(body["units"], list) or not all(
            isinstance(x, str) and re.fullmatch("[0-9a-f]{32}", x) for x in body["units"]
        ):
            raise ValueError("Invalid memory units.")
    if "builder" in body:
        builder = body["builder"]
        if (
            not isinstance(builder, dict)
            or set(builder) != {"writer", "asr"}
            or not all(
                isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9_.-]{1,128}", v)
                for v in builder.values()
            )
        ):
            raise ValueError("Invalid build identifiers.")
    spans = {}
    for s in ctx["sources"]:
        _span(s)
        if set(s) - {
            "t0",
            "t1",
            "id",
            "name",
            "duration",
            "start",
            "asr",
            "timestamp",
            "date",
            "speech_bounds",
        }:
            raise ValueError("Unknown source fields.")
        if "speech_bounds" in s and (legacy or s["speech_bounds"] != media.SPEECH_BOUNDS):
            raise ValueError("Invalid speech bounds.")
        sid = s["id"]
        if sid in spans or not _name(s["name"]) or not _name(sid):
            raise ValueError("Invalid source identity.")
        if not legacy and not re.fullmatch("[0-9a-f]{64}", body["versions"][sid]):
            raise ValueError("Invalid video identity.")
        if not legacy and (
            not number(s["duration"])
            or s["duration"] <= 0
            or abs(s["duration"] - (s["t1"] - s["t0"])) > 1e-6
        ):
            raise ValueError("Inconsistent source duration.")
        spans[sid] = (s["t0"], s["t1"])
    if not legacy:
        _geometry(body)
        _layers(body)
    for layer, info in meta["layers"].items():
        if info["status"] in ("empty", "available") and layer not in ctx:
            raise ValueError("Missing required memory layer.")
    for layer, rows in ctx.items():
        if layer in ("video", "sources"):
            continue
        if (
            layer != "asr" and not re.fullmatch(r"caption_\d+(?:s|min|h)", layer)
        ) or not isinstance(rows, list):
            raise ValueError("Invalid memory layer.")
        for row in rows:
            _span(row)
            if set(row) - {"t0", "t1", "source", "sources", "text", "unit", "start", "date"}:
                raise ValueError("Unknown interval fields.")
            if (
                not isinstance(row.get("text"), str)
                or not isinstance(row["sources"], list)
                or not row["sources"]
                or len(set(row["sources"])) != len(row["sources"])
                or any(sid not in spans for sid in row["sources"])
            ):
                raise ValueError("Invalid memory row.")
            if row["source"] != (row["sources"][0] if len(row["sources"]) == 1 else None):
                raise ValueError("Invalid row source.")
            if not legacy:
                expected = label({"t0": row["t0"]}, meta)
                if any(row.get(k) != expected.get(k) for k in ("date", "start")):
                    raise ValueError("Invalid memory date or timestamp.")
                if layer != "asr" and not row["text"].strip():
                    raise ValueError("Empty caption.")
            intervals = [spans[sid] for sid in row["sources"]]
            if any(a >= row["t1"] or b <= row["t0"] for a, b in intervals):
                raise ValueError("A row does not overlap its declared source.")
            if not legacy and (
                (meta["timeline"] == "independent" and len(intervals) != 1)
                or row["t0"] < min(a for a, b in intervals) - 1e-6
                or row["t1"] > max(b for a, b in intervals) + 1e-6
            ):
                raise ValueError("A row falls outside its declared source.")


def _cutoff(ctx, query_time):
    meta = ctx["video"]
    crossing = {}
    uncertain_cues = set()
    if meta["timeline"] != "legacy":
        old_sources = {s["id"]: s for s in ctx["sources"] if "speech_bounds" not in s}
        for row in ctx.get("asr", []):
            for sid in row["sources"]:
                s = old_sources.get(sid)
                if s is None:
                    continue
                # Older exports clipped sidecar cues to the file end but
                # kept the whole text. The original cue bound is unknown.
                uncertain = (
                    not meta.get("cutoff_verified")
                    and s["asr"] in ("srt", "vtt")
                    and _near(row["t1"], s["t1"])
                )
                if uncertain:
                    uncertain_cues.add(id(row))
                # Older captions included complete overlapping cues. Drop
                # captions and summaries that may have consumed one.
                if uncertain or row["t0"] < query_time < row["t1"]:
                    crossing[sid] = min(row["t0"], crossing.get(sid, query_time))
    for layer, rows in list(ctx.items()):
        if layer in ("video", "sources"):
            continue
        ctx[layer] = [
            r
            for r in rows
            if r["t1"] <= query_time
            and id(r) not in uncertain_cues
            and (
                layer == "asr"
                or all(r["t1"] <= crossing.get(sid, query_time) for sid in r["sources"])
            )
        ]
        if layer in meta["layers"]:
            meta["layers"][layer]["status"] = "available" if ctx[layer] else "empty"
    if "asr_status" in meta:
        meta["asr_status"] = "available" if ctx.get("asr") else "empty"
    ctx["sources"] = [s for s in ctx["sources"] if s["t0"] < query_time]
    for s in ctx["sources"]:
        s["t1"] = min(s["t1"], query_time)
        s["duration"] = s["t1"] - s["t0"]
    meta["now_s"] = query_time
    if meta["timeline"] == "legacy":
        meta["duration_s"] = min(query_time, meta["duration_s"])
        meta["now"] = _legacy_clock(query_time)
    else:
        meta["duration_s"] = sum(s["duration"] for s in ctx["sources"])
        meta["cutoff_verified"] = True


def _apply_cutoff(body, query_time=None):
    ctx = body["context"]
    meta = ctx["video"]
    saved_cutoff = meta.get("now_s")
    if query_time is None:
        if saved_cutoff is None or meta["timeline"] == "legacy" or meta.get("cutoff_verified"):
            return
        query_time = saved_cutoff
    elif not number(query_time):
        raise ValueError("Invalid cutoff.")
    _cutoff(ctx, query_time if saved_cutoff is None else min(query_time, saved_cutoff))
    body["readonly"] = True
    body["versions"] = {
        s["id"]: body["versions"][s["id"]]
        for s in ctx["sources"]
        if s["id"] in body["versions"]
    }


def _bindings(sources, versions):
    paths = {}
    if sources is None:
        return paths
    if not isinstance(sources, dict) or not set(sources) <= versions.keys():
        raise ValueError("Unknown video binding.")
    for sid, file in sources.items():
        path = Path(file).resolve()
        if not path.is_file():
            raise FileNotFoundError("Bound video missing.")
        observed = stamp(path)
        if versions[sid] is not None:
            verify(path, versions[sid])
        if stamp(path) != observed:
            raise ValueError("Video changed during binding.")
        paths[sid] = (path, observed)
    return paths


def _combined(lib, body, sources):
    """Validate all members before consulting any explicitly bound video."""

    if set(body) != {"format", "timelines"} or not isinstance(body["timelines"], list):
        raise ValueError("Invalid combined memory.")
    groups = {}
    versions = {}
    for member in body["timelines"]:
        if set(member) != {"id", "memory"}:
            raise ValueError("Invalid timeline data.")
        name, memory = member["id"], member["memory"]
        if name in groups:
            raise ValueError("Duplicate timeline ID.")
        _validate(memory)
        _apply_cutoff(memory)
        groups[name] = Collection(lib, memory, {})
        for source in memory["context"]["sources"]:
            sid = source["id"]
            versions[f"{name}:{sid}"] = memory["versions"].get(sid)
    snapshot = combined.Combined(lib, groups)
    for key, binding in _bindings(sources, versions).items():
        name, _, sid = key.partition(":")
        groups[name]._paths[sid] = binding
    return snapshot


def open_memory(lib, root, video_id, videos_dir, query_time, sources):
    try:
        if (root / "collection.json").exists():
            body, paths = _json(root / "collection.json"), {}
            if body.get("format") == combined.FORMAT:
                if any(x is not None for x in (video_id, videos_dir, query_time)):
                    raise ValueError("Use sources with full IDs. Apply cutoffs before combining.")
                return _combined(lib, body, sources)
        else:
            body, paths = _legacy(root, video_id, videos_dir)
        _validate(body)
        ctx = body["context"]
        _apply_cutoff(body, query_time)
        versions = {s["id"]: body["versions"].get(s["id"]) for s in ctx["sources"]}
        paths.update(_bindings(sources, versions))
        return Collection(lib, body, paths)
    except (AttributeError, KeyError, TypeError, IndexError, OverflowError):
        raise ValueError("Invalid memory data.") from None
