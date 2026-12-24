"""One outbound-request boundary shared by all roles and their retries."""

import contextlib
import threading
import time

from .config import PMMError, positive


class Budget:
    def __init__(self, maximum=None):
        if maximum is not None:
            positive("max_requests", maximum, integer=True)
        self.maximum = maximum
        self.reserve_root = False
        self._sent = 0
        self._notified = set()
        self._lock = threading.RLock()

    @property
    def remaining(self):
        with self._lock:
            return None if self.maximum is None else self.maximum - self._sent

    @property
    def answer_reserved(self):
        left = self.remaining
        return self.reserve_root and left is not None and left <= 1

    def admit(self, scope, notify, before_send):
        with self._lock:
            # Concurrent lookups and retries must respect the same final-turn slot.
            if self.answer_reserved and scope[0] == "submodel":
                raise PMMError("answer_reserved", "Last request reserved for Root.")
            if self.maximum is not None and self._sent >= self.maximum:
                raise PMMError(
                    "request_limit", "Request limit reached. Resume with the same cache."
                )
            if scope not in self._notified:
                notify()
                self._notified.add(scope)
            # A notice may block long enough for the operation to expire or be cancelled.
            remaining = before_send()
            self._sent += 1
            return remaining


def _tokens(value):
    return value if type(value) is int and value >= 0 else None


class Usage:
    def __init__(self):
        self.start = time.monotonic()
        self._lock = threading.Lock()
        self._cache_units = {"asr": 0, "caption": 0, "summary": 0}
        self._roles = {}

    def cached(self, kind, n):
        with self._lock:
            self._cache_units[kind] += n

    @contextlib.contextmanager
    def measure(self, role, *, retry=False, images=0, audio_seconds=0.0, local=False):
        """Count even failed requests. Missing token fields stay unknown."""
        start = time.monotonic()
        tokens = {}
        # Charge at dispatch. While a response is in flight its token counts
        # remain unknown, even if the caller asks for a live usage snapshot.
        with self._lock:
            entry = self._roles.setdefault(
                role,
                {
                    "api_calls": 0,
                    "local_calls": 0,
                    "failed": 0,
                    "retries": 0,
                    "elapsed_seconds": 0.0,
                    "images": 0,
                    "audio_seconds": 0.0,
                    "known_input_tokens": 0,
                    "known_output_tokens": 0,
                    "unknown_input_calls": 0,
                    "unknown_output_calls": 0,
                },
            )
            entry["local_calls" if local else "api_calls"] += 1
            entry["retries"] += int(retry)
            entry["images"] += images
            entry["audio_seconds"] += audio_seconds
            entry["unknown_input_calls"] += 1
            entry["unknown_output_calls"] += 1
        failed = 1
        try:
            yield tokens
            failed = 0
        finally:
            with self._lock:
                entry["failed"] += failed
                entry["elapsed_seconds"] += time.monotonic() - start
                for key in ("input", "output"):
                    amount = _tokens(tokens.get(key))
                    if amount is not None:
                        entry[f"unknown_{key}_calls"] -= 1
                        entry[f"known_{key}_tokens"] += amount

    def snapshot(self):
        with self._lock:
            roles = {k: dict(v) for k, v in self._roles.items()}
            units = self._cache_units.copy()
        totals = {
            key: sum(row[key] for row in roles.values())
            for key in (
                "api_calls",
                "local_calls",
                "failed",
                "retries",
                "known_input_tokens",
                "known_output_tokens",
                "unknown_input_calls",
                "unknown_output_calls",
            )
        }
        for row in [*roles.values(), totals]:
            for key in ("input", "output"):
                row[f"{key}_tokens"] = (
                    None if row[f"unknown_{key}_calls"] else row[f"known_{key}_tokens"]
                )
        return {
            **totals,
            "cache_hits": sum(units.values()),
            "cache_units": units,
            "elapsed_seconds": time.monotonic() - self.start,
            "roles": roles,
        }
