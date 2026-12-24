"""Read-only views of named video timelines, each with its own clock."""

from dataclasses import replace

from .library import Collection

FORMAT = "pmm.combined.1"


def _source(name, source):
    return dict(source, id=f"{name}:{source['id']}", timeline_id=name)


def _records(name, rows):
    """Qualify records on detached copies returned by the member snapshot."""
    for row in rows:
        row["timeline_id"] = name
        row["sources"] = [f"{name}:{sid}" for sid in row["sources"]]
        if row["source"] is not None:
            row["source"] = f"{name}:{row['source']}"
        if "locations" in row:
            row["time"] = [row["t0"], row["t1"]]
            for loc in row["locations"]:
                loc["timeline_id"] = name
                loc["source"] = f"{name}:{loc['source']}"
    return rows


class Combined(Collection):
    """Keep member snapshots alive without rebuilding or merging their summaries."""

    def __init__(self, lib, groups):
        if not groups:
            raise ValueError("Provide at least one named timeline.")
        members = []
        for name, group in groups.items():
            if not isinstance(name, str) or not name.isidentifier():
                raise ValueError("Use a valid identifier for each timeline name.")
            if group._body["format"] == FORMAT:
                raise ValueError("Use original videos instead of nested combinations.")
            members.append({"id": name, "memory": group._body})
        super().__init__(lib, {"format": FORMAT, "timelines": members}, {})
        self._groups = groups

    @property
    def context(self):
        ctx = {"video": {"timeline": "combined"}, "timelines": [], "sources": []}
        for name, group in self._groups.items():
            member = group.context
            ctx["timelines"].append(dict(member.pop("video"), id=name))
            ctx["sources"].extend(_source(name, s) for s in member.pop("sources"))
            for layer, rows in member.items():
                ctx.setdefault(layer, []).extend(_records(name, rows))
        return ctx

    def search(self, query):
        return [
            row
            for name, group in self._groups.items()
            for row in _records(name, group.search(query))
        ]

    def _select(self, source):
        if source is None and len(self._groups) == 1:
            source = next(iter(self._groups))
        if not isinstance(source, str) or not source:
            raise ValueError("Specify a timeline or full source ID.")
        name, separator, sid = source.partition(":")
        if name not in self._groups or (separator and not sid):
            raise ValueError("Unknown timeline or source ID.")
        return name, self._groups[name], sid if separator else None

    def read(self, start, end, *, source=None):
        name, group, sid = self._select(source)
        return _records(name, group.read(start, end, source=sid))

    def _interval(self, start, end, source):
        name, group, sid = self._select(source)
        return [(_source(name, s), a, b) for s, a, b in group._interval(start, end, sid)]

    def _lookup_bounds(self, source):
        _, group, sid = self._select(source)
        sources = group._body["context"]["sources"]
        if sid is not None:
            sources = [s for s in sources if s["id"] == sid]
        return min(s["t0"] for s in sources), max(s["t1"] for s in sources)

    def frames(self, start, end, *, source=None, fps=1.0, limit=64, max_size=512):
        name, group, sid = self._select(source)
        frames = group.frames(start, end, source=sid, fps=fps, limit=limit, max_size=max_size)
        return [replace(frame, source=f"{name}:{frame.source}") for frame in frames]

    def add(self, source, ops, *, start=None):
        raise ValueError("Add to the original video and combine the timelines again.")
