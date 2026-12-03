"""Run one REPL worker per question over a private control socket."""

import asyncio
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol


@dataclass
class Execution:
    formatted_output: str
    final_answer: str | None
    exception: dict | None


class Session(Protocol):
    initial_messages: list[dict]

    async def execute(self, code: str, *, deadline: float) -> Execution: ...


class RemoteWorkerError(RuntimeError):
    def __init__(self, kind):
        self.remote_type = kind
        super().__init__(kind)


def send(sock, value):
    payload = json.dumps(value, ensure_ascii=False).encode()
    sock.sendall(struct.pack("!I", len(payload)) + payload)


def receive(sock):
    def exact(length):
        data = bytearray()
        while len(data) < length:
            chunk = sock.recv(min(65536, length - len(data)))
            if not chunk:
                raise EOFError("Worker control socket closed")
            data.extend(chunk)
        return bytes(data)

    length = struct.unpack("!I", exact(4))[0]
    return json.loads(exact(length))


async def send_async(sock, value):
    payload = json.dumps(value, ensure_ascii=False).encode()
    await asyncio.get_running_loop().sock_sendall(sock, struct.pack("!I", len(payload)) + payload)


async def receive_async(sock):
    loop = asyncio.get_running_loop()

    async def exact(length):
        data = bytearray()
        while len(data) < length:
            chunk = await loop.sock_recv(sock, min(65536, length - len(data)))
            if not chunk:
                raise EOFError("Worker control socket closed")
            data.extend(chunk)
        return bytes(data)

    length = struct.unpack("!I", await exact(4))[0]
    return json.loads(await exact(length))


def worker_environment(temporary):
    environment = {
        name: os.environ[name]
        for name in os.environ
        if not any(word in name.upper() for word in ("KEY", "TOKEN", "SECRET", "PASSWORD", "AUTH"))
        and name != "PYTHONPATH"
    }
    environment.update(
        TMPDIR=str(temporary), OMP_NUM_THREADS="1", MALLOC_ARENA_MAX="2", CUDA_VISIBLE_DEVICES=""
    )
    return environment


class ProcessSession:
    def __init__(self, control):
        self.control = control
        self.initial_messages: list[dict] = []
        self.busy = False

    async def exchange(self, request, deadline):
        if self.busy:
            raise RuntimeError("One outstanding worker operation is allowed per question")
        self.busy = True
        try:
            async with asyncio.timeout_at(deadline):
                await send_async(self.control, request)
                reply = await receive_async(self.control)
        finally:
            self.busy = False
        if "error_type" in reply:
            raise RemoteWorkerError(reply["error_type"])
        return reply

    async def execute(self, code, *, deadline):
        request = {"command": "execute", "code": code}
        return Execution(**await self.exchange(request, deadline))


async def _stop_worker(process):
    try:
        # Signal before wait() so this PID can only identify our process group.
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    await asyncio.to_thread(process.wait, timeout=5)


@asynccontextmanager
async def open_session(question, *, memory, submodel, settings, frame_cache, deadline):
    with tempfile.TemporaryDirectory(prefix="pmm-worker-") as directory:
        temporary = Path(directory).resolve()
        parent, child = socket.socketpair()
        with parent, child:
            parent.setblocking(False)
            process = subprocess.Popen(
                [
                    sys.executable, "-IB", "-m", "pmm.worker",
                    "--fd", str(child.fileno()),
                    "--parent", str(os.getpid()),
                    "--temp", str(temporary),
                ],
                pass_fds=(child.fileno(),),
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                env=worker_environment(temporary),
                start_new_session=True,
            )
            child.close()
            session = ProcessSession(parent)
            try:
                initialized = await session.exchange(
                    {
                        "command": "initialize",
                        "question": asdict(question),
                        "max_turns": settings.max_turns,
                        "memory_dir": str(memory.memory_dir),
                        "videos_dir": str(memory.videos_dir),
                        "submodel": asdict(submodel),
                        "frame_cache": str(frame_cache) if frame_cache is not None else None,
                    },
                    min(deadline, time.monotonic() + settings.startup_s),
                )
                session.initial_messages = initialized["messages"]
                yield session
            finally:
                parent_cancelled = isinstance(sys.exc_info()[1], asyncio.CancelledError)
                cleanup = asyncio.create_task(_stop_worker(process))
                cleanup_cancelled = False
                while not cleanup.done():
                    try:
                        await asyncio.shield(cleanup)
                    except asyncio.CancelledError:
                        cleanup_cancelled = True
                    except Exception:
                        break
                if parent_cancelled or cleanup_cancelled:
                    cleanup.exception()
                    raise asyncio.CancelledError from None
                cleanup.result()
