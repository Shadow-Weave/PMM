"""A video collection and its public, source-aware operations."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from threading import Lock


@dataclass
class Result:
    """References identify successful lookups, not guarantees about each claim."""

    answer: str
    references: list[dict]
    usage: dict
    turns: int
    warnings: list[dict] = field(default_factory=list)

    def __str__(self):
        return self.answer

    def to_dict(self):
        return asdict(self)


class Video:
    """A memory snapshot. Additions replace it only after a complete build."""

    def __init__(self, agent, collection, usage):
        self._agent = agent
        self._edit_lock = Lock()
        self._collection = collection
        self.usage = usage
        self.last_usage = usage

    @property
    def context(self):
        return self._collection.context

    def search(self, query):
        return self._collection.search(query)

    def read(self, start, end, *, source=None):
        return self._collection.read(start, end, source=source)

    def frames(self, start, end, *, source=None, fps=None, limit=None):
        """Return local, timestamped PNG frames, with no model call."""
        return self._collection.frames(
            start,
            end,
            source=source,
            fps=self._agent.see_fps if fps is None else fps,
            limit=self._agent.frame_limit if limit is None else limit,
            max_size=self._agent.see_max_size,
        )

    def see(self, start, end, question="Describe what happens.", *, source=None):
        """Inspect selected frames using the configured visual service."""
        _question(question)
        snapshot = self._collection
        with self._agent._operations() as ops:
            try:
                _check_lookup(snapshot, start, end, source)
                ops.roles["submodel"].check("submodel", images=True)
                frames = snapshot.frames(
                    start,
                    end,
                    source=source,
                    fps=self._agent.see_fps,
                    limit=self._agent.frame_limit,
                    max_size=self._agent.see_max_size,
                )
                return ops.inspect([(f.time, f.png) for f in frames], question)
            finally:
                self.last_usage = ops.usage

    def save(self, path):
        self._collection.save(path)

    def delete_cache(self):
        """Forget the owned collection from the cache, leaving source files alone."""
        with self._edit_lock:
            self._agent._library.delete(self._collection)

    def add(self, source, *, start=None):
        """Serialize appends. Readers continue using the last complete snapshot."""
        with self._edit_lock, self._agent._operations() as ops:
            try:
                self._collection = self._collection.add(source, ops, start=start)
                self.usage = ops.usage
            finally:
                self.last_usage = ops.usage
        return self

    def ask(self, question, *, verbose=False):
        """Run one isolated question, reusing the memory but no earlier answers."""
        return self._ask(question, verbose=verbose)

    def _ask(self, question, *, verbose=False, budget=None):
        _question(question)
        work = self._ask_snapshot(self._collection, question, verbose, budget)
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            # A synchronous call from a notebook must not nest its event loop.
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(asyncio.run, work).result()
        return asyncio.run(work)

    async def aask(self, question, *, verbose=False, _budget=None):
        """Capture the current snapshot before the first await."""
        _question(question)
        return await self._ask_snapshot(self._collection, question, verbose, _budget)

    async def _ask_snapshot(self, snapshot, question, verbose, budget):
        from .reader import run

        with self._agent._operations(budget) as ops:
            try:
                return await run(snapshot, ops, question, verbose)
            finally:
                self.last_usage = ops.usage


def _check_lookup(snapshot, start, end, source):
    """Reject invalid visual requests before decoding or sending any frame.

    A multi-file lookup may span a real recording gap. Local frame sampling
    clips to the recorded portions, but a model must stay within the outer
    bounds of the authorized timeline or the explicitly selected source.
    """
    try:
        spans = snapshot._interval(start, end, source)
    except OverflowError:
        raise ValueError("Invalid interval.") from None
    if not spans:
        raise ValueError("No recorded interval at this location.")
    if hasattr(snapshot, "_lookup_bounds"):
        lower, upper = snapshot._lookup_bounds(source)
    else:
        sources = (
            snapshot._body["context"]["sources"] if source is None else [spans[0][0]]
        )
        lower, upper = min(s["t0"] for s in sources), max(s["t1"] for s in sources)
    if start < lower or end > upper:
        raise ValueError("Interval exceeds the selected recording or question cutoff.")


def _question(value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError("A non-empty question is required.")
