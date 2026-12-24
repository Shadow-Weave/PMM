"""Logical time, physical intervals and date labels for local collections."""

import math
import re
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

EXTENSIONS = {".mp4", ".m4v", ".mov", ".mkv", ".webm", ".avi", ".mpeg", ".mpg", ".ts", ".flv"}
LAYERS = {"caption_30s": 30, "caption_3min": 180, "caption_10min": 600, "caption_1h": 3600}


def number(x):
    return type(x) in (int, float) and math.isfinite(x)


def validate_settings(fps, window_size, asr):
    if (
        not number(fps)
        or not 0 < fps <= 60
        or type(window_size) is not int
        or not 1 <= window_size < 30
    ):
        raise ValueError("Use 0 < fps <= 60 and whole windows of 1 to 29 seconds.")
    if asr != "auto" and type(asr) is not bool:
        raise ValueError("asr must be 'auto', True or False.")


def inputs(source, timeline):
    if isinstance(source, (str, Path)):
        path = Path(source).expanduser()
        if path.is_dir():
            if timeline not in (None, "independent"):
                raise ValueError("Provide an explicit list for a continuous timeline.")
            source = sorted(
                (
                    p
                    for p in path.iterdir()
                    if p.is_file() and not p.is_symlink() and p.suffix.lower() in EXTENSIONS
                ),
                key=lambda p: [
                    int(s) if s.isdigit() else s.casefold() for s in re.split(r"(\d+)", p.name)
                ],
            )
        else:
            source = [path]
    if not isinstance(source, (tuple, list)) or not source:
        raise ValueError("Provide one or more video files.")
    dated = isinstance(source[0], dict)
    mode = timeline or ("realtime" if dated else "independent")
    if mode not in ("independent", "continuous", "realtime") or dated != (mode == "realtime"):
        raise ValueError("Provide a start for every real-time source.")
    entries = []
    seen = set()
    for item in source:
        if dated:
            if not isinstance(item, dict) or set(item) != {"path", "start"}:
                raise ValueError("Each real-time source needs path and start.")
            path, start = item["path"], item["start"]
        else:
            path, start = item, None
        if not isinstance(path, (str, Path)):
            raise ValueError("Invalid source.")  # noqa: TRY004 - normalize malformed inputs
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError("Missing video file.")
        if path in seen:
            raise ValueError("Duplicate video file.")
        seen.add(path)
        entries.append((path, start))
    return mode, entries


def zone(name):
    if name is None:
        return None
    if not isinstance(name, str):
        raise TypeError("Use a time zone name or UTC offset.")
    if re.fullmatch(r"[+-]\d\d:\d\d", name):
        return datetime.fromisoformat("2000-01-01T00:00:00" + name).tzinfo
    try:
        return ZoneInfo(name)
    except (ValueError, KeyError):
        raise ValueError("Unknown time zone.") from None


def parse_start(value, tz):
    if isinstance(value, str):
        value = datetime.fromisoformat(value)
    if not isinstance(value, datetime):
        raise TypeError("Use an ISO 8601 start.")
    if value.tzinfo is None:
        if not tz:
            raise ValueError("Provide an explicit time zone.")
        a = value.replace(tzinfo=tz, fold=0)
        b = value.replace(tzinfo=tz, fold=1)
        if a.utcoffset() != b.utcoffset():
            raise ValueError("Ambiguous or nonexistent local time; include an offset.")
        value = a
    return value


def day_origin(timestamp, tz):
    # Some zones skip 00:00 on the first day of summer time. Map the
    # intended wall midnight to the same instant on export and import.
    first = datetime.fromtimestamp(timestamp, tz)
    return first.replace(hour=0, minute=0, second=0, microsecond=0, fold=0).timestamp()


def arrange(sources, mode, tzname=None, origin=None):
    if mode == "realtime":
        tz = zone(tzname)
        for s in sources:
            stamp = parse_start(s["start"], tz)
            s["start"] = stamp.isoformat(timespec="microseconds")
            s["timestamp"] = stamp.timestamp()
        sources.sort(key=lambda s: s["timestamp"])
        if tz is None:
            tzname = sources[0]["start"][-6:]
            tz = zone(tzname)
        if origin is None:
            origin = day_origin(sources[0]["timestamp"], tz)
    elif tzname is not None:
        raise ValueError("A time zone requires real-time sources.")
    cursor = None
    for s in sources:
        t0 = (
            round(s["timestamp"] - origin, 6)
            if mode == "realtime"
            else (cursor or 0)
            if mode == "continuous"
            else 0
        )
        if mode == "realtime" and cursor is not None and t0 < cursor - 1e-7:
            raise ValueError("Overlapping recordings.")
        s.update(t0=t0, t1=t0 + s["duration"])
        cursor = s["t1"]
        if mode == "realtime":
            s["date"] = datetime.fromtimestamp(s["timestamp"], tz).date().isoformat()
    return {"timeline": mode, "timezone": tzname, "origin": origin}


def label(row, meta):
    if meta["timeline"] == "realtime":
        tz = zone(meta["timezone"])
        t = datetime.fromtimestamp(meta["origin"] + row["t0"], tz)
        row.update(date=t.date().isoformat(), start=t.isoformat())
    return row


def pieces(sources, t0, t1, source=None):
    return [
        (s, max(t0, s["t0"]), min(t1, s["t1"]))
        for s in sources
        if (source is None or source == s["id"]) and s["t0"] < t1 and s["t1"] > t0
    ]
