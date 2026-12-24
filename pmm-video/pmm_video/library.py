"""Public SDK storage and read-only views over local video memory."""

import json
import math
import os
import tempfile
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path

from . import media
from .cache import encode, index, stamp, verify
from .timeline import LAYERS, arrange, inputs, label, number, pieces, validate_settings


def _write_json(path, value):
    """Publish a complete snapshot or leave the previous file intact."""
    body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(body + b"\n")
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def _rows(ctx):
    for layer, rows in ctx.items():
        if layer == "asr" or layer.startswith("caption_"):
            for row in rows:
                yield dict(row, layer=layer)


def _sidecars(path):
    """Track both precedence candidates, including additions and removals."""

    def state(file):
        try:
            return stamp(file), file.is_symlink()
        except FileNotFoundError:
            return None

    return tuple(state(path.with_suffix(ext)) for ext in (".srt", ".vtt"))


class Collection:
    """A snapshot with caller-authorized local file bindings."""

    def __init__(self, lib, body, paths, identity=None, revision=None):
        self._lib = lib
        self._body = body
        self._paths = paths
        self._identity = identity
        self._revision = revision
        self._observed = set()

    @property
    def context(self):
        return deepcopy(self._body["context"])

    def _hits(self, rows):
        sources = {s["id"]: s for s in self._body["context"]["sources"]}
        result = []
        for row in rows:
            locations = []
            for sid in row["sources"]:
                s = sources[sid]
                lo, hi = max(s["t0"], row["t0"]), min(s["t1"], row["t1"])
                locations.append(
                    {
                        "source": sid,
                        "video": s["name"],
                        "start": lo - s["t0"],
                        "end": hi - s["t0"],
                        "timeline": self._body["context"]["video"]["timeline"],
                        "timeline_start": lo,
                        "timeline_end": hi,
                        "version": self._body["versions"].get(sid),
                    }
                )
            result.append(dict(deepcopy(row), locations=locations))
        return result

    def search(self, query):
        if not isinstance(query, str) or not query.strip():
            raise ValueError("Provide a non-empty query.")
        return self._hits(
            [r for r in _rows(self._body["context"]) if query.casefold() in r["text"].casefold()]
        )

    def _interval(self, start, end, source):
        if not number(start) or not number(end) or start >= end:
            raise ValueError("Expected finite start < end.")
        ctx = self._body["context"]
        sources = ctx["sources"]
        if source is None:
            if len(sources) > 1 and ctx["video"]["timeline"] == "independent":
                raise ValueError("Specify a source ID for independent videos.")
        elif not isinstance(source, str) or not any(s["id"] == source for s in sources):
            raise ValueError("Unknown source ID.")
        return pieces(sources, start, end, source)

    def read(self, start, end, *, source=None):
        spans = {s["id"]: (a, b) for s, a, b in self._interval(start, end, source)}
        return self._hits(
            [
                r
                for r in _rows(self._body["context"])
                if any(
                    sid in spans and r["t0"] < spans[sid][1] and r["t1"] > spans[sid][0]
                    for sid in r["sources"]
                )
            ]
        )

    def frames(self, start, end, *, source=None, fps=1.0, limit=64, max_size=512):
        if not number(fps) or not 0 < fps <= 60 or type(limit) is not int or not 1 <= limit <= 64:
            raise ValueError("Expected 0 < fps <= 60 and a frame limit of 1 to 64.")
        spans = self._interval(start, end, source)
        # A sampling cap cannot waive authorization for any requested source.
        checked = {}
        for s, _, _ in spans:
            sid = s["id"]
            path, expected = self._paths.get(sid, (None, None))
            if path is None or not path.is_file():
                raise FileNotFoundError("Video unavailable. Reopen with sources={id: path}.")
            observed = stamp(path)
            if observed != expected:
                version = self._body["versions"].get(sid)
                if not version:
                    raise ValueError("Source changed. Reopen with an explicit video binding.")
                verify(path, version)
            checked[sid] = (path, observed)

        def check_versions():
            if any(stamp(path) != state for path, state in checked.values()):
                raise ValueError("Video changed while reading frames.")

        check_versions()
        count = [max(1, math.ceil((b - a) * fps - 1e-9)) for _, a, b in spans]
        n = sum(count)
        picks = range(n) if n <= limit else [i * (n - 1) // max(1, limit - 1) for i in range(limit)]
        frames = []
        offset = 0
        for (s, a, b), length in zip(spans, count, strict=True):
            lo, hi = a - s["t0"], b - s["t0"]
            targets = [lo + (i - offset) / fps for i in picks if offset <= i < offset + length]
            offset += length
            if not targets:
                continue
            sid = s["id"]
            path, before = checked[sid]
            if stamp(path) != before:
                raise ValueError("Video changed before frame sampling.")
            for t, png in media.sample(path, lo, hi, targets=targets, max_size=max_size):
                frames.append(media.Frame(png, sid, s["name"], t + s["t0"], t, lo, hi))
            if stamp(path) != before:
                raise ValueError("Video changed while reading frames.")
        check_versions()
        return sorted(frames, key=lambda frame: frame.time)

    def add(self, source, ops, *, start=None):
        if self._body.get("readonly"):
            raise ValueError("This memory is read-only.")
        if self._body.get("builder") != self._lib.builder:
            raise ValueError(
                "The original build configuration is unknown or different. Reload the sources before adding videos."
            )
        meta = self._body["context"]["video"]
        if start is not None:
            source = [{"path": source, "start": start}]
        elif isinstance(source, dict):
            source = [source]
        return self._lib._load(
            source,
            ops,
            previous=self,
            timeline=meta["timeline"],
            timezone=meta["timezone"],
            **self._body["settings"],
        )

    def save(self, path):
        out = Path(path)
        if out.is_symlink() or (out.exists() and (not out.is_dir() or any(out.iterdir()))):
            raise ValueError("Choose an empty export directory.")
        out.mkdir(mode=0o700, parents=True, exist_ok=True)
        # Serialize publishers without claiming a directory another process filled.
        marker = out / ".saving"
        marker.touch(mode=0o600, exist_ok=False)
        try:
            if any(p != marker for p in out.iterdir()):
                raise ValueError("Choose an empty export directory.")
            _write_json(out / "collection.json", self._body)
        finally:
            marker.unlink(missing_ok=True)


class Library:
    """Local defaults. No I/O or credential checks until a method is called."""

    def __init__(self, cache_dir, *, writer_id, asr_id, max_concurrency):
        if type(max_concurrency) is not int or max_concurrency < 1:
            raise ValueError("max_concurrency must be a positive integer.")
        self.cache_dir = Path(cache_dir).expanduser()
        self.writer_id = writer_id
        self.asr_id = asr_id
        self.max_concurrency = max_concurrency

    @property
    def builder(self):
        # The SDK passes version identifiers here, never endpoints or credentials.
        return {"writer": self.writer_id, "asr": self.asr_id}

    def preview(self, source, **kwargs):
        return self._load(source, None, **kwargs)

    def load(self, source, ops, **kwargs):
        return self._load(source, ops, **kwargs)

    def load_memory(self, path, *, video_id=None, videos_dir=None, query_time=None, sources=None):
        from .archive import open_memory

        return open_memory(self, Path(path), video_id, videos_dir, query_time, sources)

    def delete(self, collection):
        if collection._lib is not self or not collection._identity:
            raise ValueError("Only a snapshot owned by this library can be deleted.")
        with index(self.cache_dir) as db:
            db.delete(collection._identity, collection._revision)

    @staticmethod
    def _check_subtitles(previous):
        # Only the original collection observed sidecars on this machine.
        # Rebinding an exported video does not require a copy of its subtitles.
        if not previous or previous._identity is None:
            return
        ctx = previous._body["context"]
        rows = {}
        for row in ctx["asr"]:
            rows.setdefault(row["source"], []).append((row["t0"], row["t1"], row["text"]))
        for source in ctx["sources"]:
            sid = source["id"]
            if sid not in previous._observed:
                continue
            path, _ = previous._paths[sid]
            if not path.is_file():
                continue
            kind, current = media.subtitles(path, source["duration"])
            original = source["asr"] if source["asr"] in ("srt", "vtt") else None
            start = source["t0"]
            now = [(r["t0"] + start, r["t1"] + start, r["text"]) for r in current]
            if kind != original or (kind and now != rows.get(sid, [])):
                raise ValueError("Subtitles changed. Reload the collection before adding videos.")

    def _load(
        self,
        source,
        ops,
        *,
        timeline=None,
        fps=1,
        window_size=10,
        asr="auto",
        timezone=None,
        rebuild=False,
        previous=None,
    ):
        validate_settings(fps, window_size, asr)
        if type(rebuild) is not bool:
            raise ValueError("rebuild must be boolean.")
        mode, entries = inputs(source, timeline)
        settings = {"fps": float(fps), "window_size": window_size, "asr": asr}
        old = previous._body if previous else {}
        old_ctx = old.get("context", {})
        paths = dict(previous._paths) if previous else {}
        sources = deepcopy(old_ctx.get("sources", []))
        versions = dict(old.get("versions", {}))
        incoming = {}
        watched = {}
        with index(self.cache_dir, preview=ops is None) as db:
            # Revalidate existing bindings before any paid work on an append.
            # An unbound export can still be extended using its verified text.
            for sid, (path, prior) in paths.items():
                if path.is_file() and stamp(path) != prior:
                    state = stamp(path)
                    verify(path, versions[sid])
                    paths[sid] = (path, state)
            if previous:
                for sid in previous._observed:
                    path, _ = paths[sid]
                    if path.is_file():
                        watched[path] = _sidecars(path)
            self._check_subtitles(previous)
            # A new cache cannot identify the original file by its old source ID.
            # Rebind matching media before disambiguating it from a separate copy.
            unbound = {
                value
                for key, value in versions.items()
                if key not in paths or not paths[key][0].is_file()
            }
            for path, start in entries:
                before = stamp(path)
                watched[path] = _sidecars(path)
                duration, has_audio = media.probe(path)
                if stamp(path) != before:
                    raise ValueError("Video changed during probing.")
                sub, rows = media.subtitles(path, duration)
                kind = sub or (
                    "transcription"
                    if has_audio and asr is not False
                    else "disabled"
                    if has_audio
                    else "no_audio"
                )
                version, sid, state = db.asset(path)
                if state != before:
                    raise ValueError("Video changed during probing.")
                if sid in versions or any(state[:2] == st[:2] for p, st in paths.values()):
                    raise ValueError("Duplicate video source.")
                if version in unbound:
                    raise ValueError("Rebind the matching original before adding another copy.")
                versions[sid] = version
                paths[sid] = (path, state)
                sources.append(
                    {
                        "id": sid,
                        "name": path.name,
                        "duration": duration,
                        "start": start,
                        "asr": kind,
                        "speech_bounds": media.SPEECH_BOUNDS,
                    }
                )
                incoming[sid] = (path, rows, state)
            meta = arrange(sources, mode, timezone, old_ctx.get("video", {}).get("origin"))
            identity = encode(
                [
                    meta,
                    self.builder,
                    settings,
                    [(s["id"], versions[s["id"]], s["start"]) for s in sources],
                ]
            )

            def guard(selected=None):
                # Check the full plan at its boundaries and only the inputs
                # to each paid operation when executing a large collection.
                for sid in paths if selected is None else selected:
                    if sid not in paths:
                        continue
                    path, state = paths[sid]
                    if path in watched and _sidecars(path) != watched[path]:
                        raise ValueError(
                            "Subtitles changed during the build. Reload to confirm the new inputs."
                        )
                    if (sid in incoming or path in watched or path.is_file()) and stamp(
                        path
                    ) != state:
                        raise ValueError("Video changed during the build.")

            # Normalize both fresh sidecars and reopened records to timeline
            # coordinates, independent of paths, file timestamps and cue numbers.
            subtitles = {s["id"]: [s["asr"], []] for s in sources if s["asr"] in ("srt", "vtt")}
            for row in old_ctx.get("asr", []):
                if row["source"] in subtitles:
                    subtitles[row["source"]][1].append([row["t0"], row["t1"], row["text"]])
            for s in sources:
                sid = s["id"]
                if sid in subtitles and sid in incoming:
                    subtitles[sid][1].extend(
                        [row["t0"] + s["t0"], row["t1"] + s["t0"], row["text"]]
                        for row in incoming[sid][1]
                    )
            guard()
            db.begin(identity, rebuild, subtitles)
            build = _Build(self, db, sources, settings, meta, versions, incoming, old, guard)
            try:
                plan = build.run(None)
                if ops is None:
                    return plan
                ops.preflight(
                    writer=plan["needs_writer"],
                    asr=plan["needs_asr"],
                    damaged_units=plan["damaged_units"],
                )
                guard()
                body = build.run(ops)
                guard()
                revision = db.publish(identity, body, body["units"])
                collection = Collection(self, body, paths, identity, revision)
                collection._observed = set(incoming)
                if previous:
                    collection._observed.update(previous._observed)
                return collection
            except BaseException:
                if ops is not None:
                    db.fail()
                raise


class _Build:
    def __init__(self, lib, db, sources, settings, meta, versions, incoming, old, guard):
        self.guard = guard
        self.lib, self.db, self.sources, self.settings = lib, db, sources, settings
        self.meta, self.versions, self.incoming, self.old = meta, versions, incoming, old

        context = old.get("context", {})
        self.prior_units = set(old.get("units", []))
        # Empty speech blocks consumed a transcription request but have no
        # visible row. Their cache dependencies still belong to this snapshot.
        self.hidden_units = self.prior_units - {r.get("unit") for r in _rows(context)}
        self.prior_summaries = {
            (layer, r["t0"], r["t1"], tuple(r["sources"])): r
            for layer in LAYERS
            for r in context.get(layer, [])
        }

    def group(self, kind, jobs, reuse=None):
        """Each job is a stable dependency key and a zero-argument request."""
        result = []
        todo = []
        for i, (key, fn) in enumerate(jobs):
            key = encode(key)
            item = reuse[i] if reuse and i in reuse else self.db.get(key, allow_empty=kind == "asr")
            if item is None:
                todo.append((len(result), key, fn))
            result.append(item)
        hits = len(jobs) - len(todo)
        self.counts[kind]["cached"] += hits
        self.counts[kind]["pending"] += len(todo)
        if self.ops is None:
            return [v or {"uid": None, "text": ""} for v in result]
        if hits:
            self.ops.cached(kind, hits)
        self.db.schedule(len(todo))
        self.ops.progress(f"{kind}: {hits} reused, {len(todo)} pending")

        def persist(i, key, future):
            text = future.result()
            if kind != "asr" and (not isinstance(text, str) or not text.strip()):
                raise ValueError("Empty writer response.")
            result[i] = self.db.put(key, text)

        # Bound both outstanding requests and decoded media in memory.
        workers = self.lib.max_concurrency
        with ThreadPoolExecutor(max_workers=workers) as pool:
            for start in range(0, len(todo), workers):
                pending = []
                error = None
                try:
                    for i, key, fn in todo[start : start + workers]:
                        pending.append((i, key, pool.submit(fn)))
                    for i, key, future in pending:
                        try:
                            persist(i, key, future)
                        except Exception as exc:  # noqa: BLE001 - persist successful siblings
                            error = error or exc
                except KeyboardInterrupt:
                    cancel = getattr(self.ops, "cancel", None)
                    if cancel is not None:
                        cancel()
                    for _, _, future in pending:
                        future.cancel()
                    for i, key, future in pending:
                        if result[i] is None and not future.cancelled():
                            try:
                                if self.db.get(key, allow_empty=kind == "asr") is None:
                                    persist(i, key, future)
                            except Exception:  # noqa: BLE001, S110 - keep the original interrupt
                                pass
                    raise
                if error is not None:
                    raise error
        self.units.update(v["uid"] for v in result)
        return result

    def local(self, s):
        sid = s["id"]
        path, subtitles, state = self.incoming[sid]
        rows = list(subtitles)
        version = self.versions[sid]
        size = self.settings["window_size"]
        fps = self.settings["fps"]
        windows = [
            (i, min(i + size, s["duration"])) for i in range(0, math.ceil(s["duration"]), size)
        ]
        if s["asr"] == "transcription":
            # Stable PCM boundaries make transcript units independent of caption sampling.
            audio_size = 10
            wavs = iter(media.audio_windows(path, audio_size))
            pos = -1
            for i, t0 in enumerate(range(0, math.ceil(s["duration"]), audio_size)):
                t1 = min(t0 + audio_size, s["duration"])
                key = ["pcm16-v1", self.lib.asr_id, version, t0, t1]
                item = self.db.get(encode(key), allow_empty=True)
                if item is None:
                    while pos < i:
                        wav = next(wavs, None)
                        pos += 1
                    # WAV is written by our PCM encoder. Skip digital silence, including
                    # padding where the video extends past the end of the audio track.
                    if wav is None or not any(memoryview(wav)[44:]):
                        if self.ops is not None:
                            self.units.add(self.db.put(encode(key), "", local=True)["uid"])
                        continue
                    if stamp(path) != state:
                        raise ValueError("Video changed before transcription.")

                    def transcribe(audio=wav):
                        self.guard([sid])
                        return self.ops.transcribe(audio)

                    item = self.group("asr", [(key, transcribe)])[0]
                else:
                    self.counts["asr"]["cached"] += 1
                    if self.ops is not None:
                        self.ops.cached("asr")
                        self.units.add(item["uid"])
                if item["text"].strip() or item["uid"] is None:
                    rows.append({"t0": t0, "t1": t1, "text": item["text"], "unit": item["uid"]})
        jobs = []
        for t0, t1 in windows:
            # A cue is indivisible. First include its text when the window
            # covers its end, so earlier captions cannot expose later speech.
            speech = [r for r in rows if t0 < r["t1"] <= t1]
            key = ["fine-v1", self.lib.writer_id, version, t0, t1, fps, size, speech]

            def caption(a=t0, b=t1, words=speech):
                self.guard([sid])
                frames = list(
                    media.sample(
                        path,
                        a,
                        b,
                        fps=fps,
                        limit=max(1, math.ceil((b - a) * fps)),
                        active_if_empty=True,
                    )
                )
                self.guard([sid])
                if not frames and not words:
                    raise ValueError("No frames in the selected video interval.")
                return self.ops.caption(frames, "\n".join(x["text"] for x in words))

            jobs.append((key, caption))
        result = self.group("caption", jobs)

        def timed(a, b, text, unit):
            return label(
                {
                    "t0": a + s["t0"],
                    "t1": b + s["t0"],
                    "source": sid,
                    "sources": [sid],
                    "text": text,
                    "unit": unit,
                },
                self.meta,
            )

        return (
            [timed(r["t0"], r["t1"], r["text"], r.get("unit")) for r in rows],
            [timed(a, b, v["text"], v["uid"]) for (a, b), v in zip(windows, result, strict=True)],
        )

    def run(self, ops):
        self.ops = ops
        self.units = self.hidden_units.copy()
        self.counts = {k: {"cached": 0, "pending": 0} for k in ("asr", "caption", "summary")}
        size = self.settings["window_size"]
        fine = f"caption_{size}s"
        old = self.old.get("context", {})
        meta = dict(
            self.meta,
            duration_s=sum(s["duration"] for s in self.sources),
            fps=self.settings["fps"],
            window_size=size,
            asr=self.settings["asr"],
        )
        ctx = {"video": meta, "sources": self.sources, "asr": list(old.get("asr", []))}
        ctx[fine] = list(old.get(fine, []))
        self.counts["caption"]["cached"] += len(ctx[fine])
        self.units.update(row["unit"] for row in [*ctx["asr"], *ctx[fine]] if row.get("unit"))
        if ops is not None and ctx[fine]:
            ops.cached("caption", len(ctx[fine]))
        for s in self.sources:
            if s["id"] in self.incoming:
                asr, rows = self.local(s)
                ctx["asr"].extend(asr)
                ctx[fine].extend(rows)
        for rows in (ctx["asr"], ctx[fine]):
            rows.sort(key=lambda r: r["t0"])
        meta["asr_status"] = "available" if ctx["asr"] else "empty"
        meta["audio_window_s"] = 10
        meta["window_origin"] = "file_start"
        current = ctx[fine]
        meta["layers"] = {
            fine: {"seconds": size, "status": "available"},
            "asr": {"status": meta["asr_status"]},
        }
        for layer, seconds in LAYERS.items():
            groups = {}
            for r in current:
                axis = r["source"] if meta["timeline"] == "independent" else None
                groups.setdefault((axis, math.floor(r["t0"] / seconds)), []).append(r)
            # Independent sources each have their own reduction tree. A long
            # neighbor must not cause an extra summary for a one-window clip.
            active = {axis for (axis, _), rows in groups.items() if len(rows) > 1}
            if not active:
                meta["layers"][layer] = {"seconds": seconds, "status": "skipped"}
                continue
            carry = (
                [r for r in current if r["source"] not in active]
                if meta["timeline"] == "independent"
                else []
            )
            selected = [children for (axis, _), children in groups.items() if axis in active]
            jobs = []
            reuse = {}
            for i, children in enumerate(selected):
                # An export may be reopened in an empty cache. Unchanged
                # groups retain their exact output and identifier on append.
                if self.prior_summaries and all(
                    c.get("unit") in self.prior_units for c in children
                ):
                    ids = tuple(dict.fromkeys(sid for c in children for sid in c["sources"]))
                    old_key = (layer, children[0]["t0"], max(c["t1"] for c in children), ids)
                    prior = self.prior_summaries.get(old_key)
                    if prior and prior.get("unit") in self.prior_units:
                        reuse[i] = {"uid": prior["unit"], "text": prior["text"]}
                key = ["summary-v1", self.lib.writer_id, layer, children]

                def summarize(group=children, name=layer):
                    self.guard({sid for child in group for sid in child["sources"]})
                    return ops.summarize(name, deepcopy(group))

                jobs.append((key, summarize))
            results = self.group("summary", jobs, reuse)
            current = []
            for group, item in zip(selected, results, strict=True):
                ids = list(dict.fromkeys(i for child in group for i in child["sources"]))
                current.append(
                    label(
                        {
                            "t0": group[0]["t0"],
                            "t1": max(r["t1"] for r in group),
                            "sources": ids,
                            "source": ids[0] if len(ids) == 1 else None,
                            "text": item["text"],
                            "unit": item["uid"],
                        },
                        meta,
                    )
                )
            ctx[layer] = current
            if carry:
                current = sorted([*current, *carry], key=lambda row: row["t0"])
            meta["layers"][layer] = {"seconds": seconds, "status": "available"}
        if ops is None:
            caption = self.counts["caption"]
            unknowns = []
            if len(self.incoming) > 1 and caption["pending"]:
                unknowns.append(
                    "Pending counts are upper bounds. Identical new inputs can share work during the build."
                )
            if self.counts["asr"]["pending"]:
                unknowns.append("Transcript-dependent work can change after speech recognition.")
            return dict(
                files=len(self.sources),
                duration=meta["duration_s"],
                timeline=meta["timeline"],
                windows=sum(caption.values()),
                **caption,
                needs_asr=bool(self.counts["asr"]["pending"]),
                needs_writer=bool(caption["pending"] or self.counts["summary"]["pending"]),
                damaged_units=len(self.db.damaged),
                asr=self.counts["asr"],
                summaries=self.counts["summary"],
                unknowns=unknowns,
            )
        return {
            "format": "pmm.collection.2",
            "builder": self.lib.builder,
            "context": ctx,
            "versions": self.versions,
            "settings": self.settings,
            "units": sorted(self.units),
        }
