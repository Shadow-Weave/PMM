"""Atomic publication for JSON artifacts."""

import json
import os
from pathlib import Path
import tempfile


def write_atomic(path, write):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent)
    try:
        with os.fdopen(descriptor, "wb") as stream:
            write(stream)
        os.replace(temporary, path)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_json(path, value):
    body = json.dumps(value, ensure_ascii=False, allow_nan=False).encode("utf-8")
    write_atomic(path, lambda stream: stream.write(body + b"\n"))
