"""Single-question Python sessions for PMM's model-driven search loop."""

from __future__ import annotations

import ast
import asyncio
import inspect
import io
import keyword
import math
import symtable
import sys
import sysconfig
import time
import tokenize
import unicodedata
from collections.abc import Callable, Mapping
from contextlib import AsyncExitStack, asynccontextmanager, suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic_monty import (
    AsyncFunctionSnapshot,
    AsyncMonty,
    AsyncNameLookupSnapshot,
    MontyComplete,
    MontyCrashedError,
    MontyError,
    MontyRuntimeError,
    MontySyntaxError,
)

from ._generators import adapt_expressions, source_line
from ._guest import METADATA, SETUP

_MODULES = frozenset(
    ["re", "math", "json", "collections", "itertools", "datetime", "statistics", "sys"]
)
_NAMES = ("see", "see_batched", "llm_query", "llm_query_batched")
_ALIASES = {"rlm_query": "llm_query", "rlm_query_batched": "llm_query_batched"}
_FORBIDDEN = {
    "open",
    "eval",
    "exec",
    "compile",
    "locals",
    "globals",
    "__import__",
    "__builtins__",
    "_AnswerDict",
}


@dataclass(frozen=True)
class Execution:
    """One turn's bounded observation. A submission can precede an exception."""

    formatted_output: str
    final_answer: str | None
    exception: dict | None
    truncated: bool
    stdout: str
    stderr: str
    tool_errors: tuple[str, ...]


class _Output:
    """Keep bounded stream prefixes and count omitted Unicode characters."""

    def __init__(self, limit):
        self.limit = limit
        self.total = {"stdout": 0, "stderr": 0}
        self.buf = {"stdout": io.StringIO(), "stderr": io.StringIO()}
        self.tool_errors = []

    def __call__(self, stream, text):
        self.buf[stream].write(text[: max(0, self.limit - self.total[stream])])
        self.total[stream] += len(text)

    def result(self, names, answer, exception):
        out, err = (self.buf[k].getvalue() for k in ("stdout", "stderr"))
        parts = ["\n" + text for text in (out, err) if text]
        parts.append(f"REPL variables: {names}\n")
        body = "\n\n".join(parts)
        count = len(body) + sum(self.total.values()) - len(out) - len(err)
        if count > self.limit:
            body = body[: self.limit] + f"... + [{count - self.limit} chars...]"
        return Execution(
            body,
            answer,
            exception,
            count > self.limit,
            out,
            err,
            tuple(self.tool_errors),
        )


def _reserved(name):
    return name in _FORBIDDEN or name.startswith("_pmm_")


def _check_names(node):
    # Some binding sites store strings, not Name nodes. This includes pattern
    # matching, exception aliases and the type parameters added in Python 3.12.
    if isinstance(node, ast.Global):
        raise PermissionError("operation not allowed")
    if isinstance(node, ast.Nonlocal):
        names = node.names
    elif isinstance(node, ast.Name):
        names = (node.id,)
    elif isinstance(node, ast.arg):
        names = (node.arg,)
    elif isinstance(node, ast.alias):
        names = (node.name, node.asname)
    elif isinstance(node, ast.MatchMapping):
        names = (node.rest,)
    else:
        names = (getattr(node, "name", None),)
    if any(isinstance(name, str) and _reserved(name) for name in names):
        raise PermissionError("reserved interpreter name")


def _validate(code: str) -> tuple[str, tuple[str, ...]]:
    """Constrain the supported subset. The worker remains the isolation boundary."""
    if len(code) > 65536:
        raise ValueError("code length limit")
    tree = ast.parse(code, filename="<string>")
    # Preserve print(..., file=sys.stderr) without exposing the rest of sys.
    streams = {
        node.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.ctx, ast.Load)
        and node.attr in ("stdout", "stderr")
    }
    for node in ast.walk(tree):
        _check_names(node)
        if isinstance(node, ast.Name) and node.id == "sys" and node not in streams:
            raise PermissionError("only sys.stdout and sys.stderr are supported")
        if isinstance(node, ast.alias) and node.name == "sys" and node.asname:
            raise PermissionError("sys aliases are not supported")
        if (
            isinstance(node, ast.ImportFrom)
            and node.module == "sys"
            and any(item.name not in ("stdout", "stderr") for item in node.names)
        ):
            raise PermissionError("only sys.stdout and sys.stderr are supported")
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            mods = (
                [n.name for n in node.names]
                if isinstance(node, ast.Import)
                else [node.module]
            )
            if getattr(node, "level", None) or any(m not in _MODULES for m in mods):
                raise PermissionError("module not allowed")
        if isinstance(node, ast.alias) and node.name == "*":
            raise PermissionError("star import not allowed")
        if isinstance(node, (ast.Yield, ast.YieldFrom, ast.Await)):
            raise NotImplementedError("generator functions and await are not supported")
    # Wrapping the cell in a function must not make a top-level return legal.
    pending = list(tree.body)
    while pending:
        node = pending.pop()
        if isinstance(node, ast.Return):
            raise SyntaxError(  # noqa: TRY004 - preserve guest syntax diagnostics
                "'return' outside function",
                ("<string>", node.lineno, node.col_offset + 1, None),
            )
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            pending.extend(ast.iter_child_nodes(node))
    # Monty lists captured variables last in locals(). Give new bindings their
    # lexical order, including variables captured by nested functions.
    order = tuple(symtable.symtable(code, "<string>", "exec").get_identifiers())
    return adapt_expressions(code, tree), order


def _turn(code: str, names: list[str], order: tuple[str, ...]) -> str:
    # Only validated identifiers can enter the next function signature.
    if (
        type(names) is not list
        or any(
            type(k) is not str
            or not k.isidentifier()
            or keyword.iskeyword(k)
            or _reserved(k)
            or unicodedata.normalize("NFKC", k) != k
            for k in names
        )
        or len(names) != len(set(names))
    ):
        raise ValueError("invalid session bindings")
    # Python 3.12+ splits f-strings into tokens. Preserve continuation lines
    # across the whole literal, including any nested replacement fields.
    keep = set()
    starts = []
    for tok in tokenize.generate_tokens(io.StringIO(code).readline):
        if tok.type == tokenize.STRING:
            keep.update(range(tok.start[0] + 1, tok.end[0] + 1))
        elif tokenize.tok_name[tok.type] in ("FSTRING_START", "TSTRING_START"):
            starts.append(tok.start[0])
        elif tokenize.tok_name[tok.type] in ("FSTRING_END", "TSTRING_END"):
            keep.update(range(starts.pop() + 1, tok.end[0] + 1))
    indented = "\n".join(
        s if i in keep else "    " + s for i, s in enumerate(code.split("\n"), 1)
    )
    return (
        f"def _pmm_turn({','.join(names)}):\n"
        + indented
        + f"\n    return _pmm_locals()\n_pmm_commit(_pmm_turn(**_pmm_saved), {order!r})\n"
    )


def _runtime_binary():
    # Resolve only interpreter installation paths. Never search PATH or MONTY_BIN.
    name = "monty.exe" if sys.platform == "win32" else "monty"
    binary = Path(sysconfig.get_path("scripts")) / name
    if binary.is_file():
        return binary
    try:
        user = sysconfig.get_path("scripts", sysconfig.get_preferred_scheme("user"))
    except KeyError:
        user = None
    if user and (Path(user) / name).is_file():
        return Path(user) / name
    raise RuntimeError("Install pydantic-monty-runtime in the Python environment.")


@asynccontextmanager
async def _worker_errors():
    """Sanitize worker failures outside the recoverable cell error handler."""
    try:
        yield
    except MontyError as exc:
        if isinstance(exc, MontyCrashedError) and exc.timed_out:
            raise TimeoutError("execution time limit") from None
        if isinstance(exc, MontyRuntimeError):
            cause = exc.exception()
            if isinstance(cause, (TimeoutError, MemoryError)):
                raise type(cause)("execution resource limit") from None
        raise RuntimeError("execution worker unavailable") from None


def _placeholder():
    raise AssertionError("external calls require explicit dispatch")


def _check_data(value: Any) -> None:
    """Only small, plain data may cross the tool interface in either direction."""
    remaining = 1024 * 1024
    pending = [(value, 0)]
    for _ in range(4096):
        if not pending:
            return
        item, depth = pending.pop()
        if depth > 8:
            break
        if type(item) in (list, tuple, dict):
            if len(item) > 1024:
                break
            items = item.items() if type(item) is dict else item
            pending.extend((v, depth + 1) for v in items)
        elif type(item) is str:
            remaining -= len(item)
            if remaining < 0:
                break
        elif item is not None and type(item) not in (int, float, bool):
            break
    raise ValueError("invalid tool data")


class MontySession:
    """Own one fresh worker and the host callbacks authorized for this question.

    Callbacks receive plain data only. The host validates media sources and
    intervals, enforces request budgets and handles provider errors. Blocking
    work must use async callbacks so cancellation can reach an in-flight tool.
    """

    def __init__(
        self,
        context: dict,
        tools: Mapping[str, Callable],
        *,
        initial_messages: list[dict] | None = None,
        startup_s: float = 45,
        execute_s: float = 15,
        question_s: float = 120,
        max_memory: int = 512 * 1024**2,
        output_chars: int = 19800,
    ):
        if (
            any(
                not math.isfinite(v) or v <= 0
                for v in (startup_s, execute_s, question_s)
            )
            or type(max_memory) is not int
            or max_memory <= 0
            or type(output_chars) is not int
            or not 0 < output_chars <= 1024**2
        ):
            raise ValueError("invalid execution limits")
        self._context = context
        self._tools = {k: v for k, v in tools.items() if k in _NAMES}
        self._tools.update(
            {k: self._tools[v] for k, v in _ALIASES.items() if v in self._tools}
        )
        self.initial_messages = initial_messages or []
        self._startup, self._execute, self._question = startup_s, execute_s, question_s
        self._memory, self._limit = max_memory, output_chars
        self._stack = AsyncExitStack()
        self._active = False
        self._started = False
        self._running = None
        self._names = ["answer", "json", "context_0", "context"]
        self._shown = ["answer", "context_0", "context"]

    async def __aenter__(self):
        if self._started:
            raise RuntimeError("session cannot be reused")
        self._started = True
        self._end = time.monotonic() + self._question
        try:
            async with (
                _worker_errors(),
                asyncio.timeout(min(self._startup, self._question)),
            ):
                pool = await self._stack.enter_async_context(
                    AsyncMonty(
                        binary_path=_runtime_binary(),
                        min_processes=0,
                        max_processes=1,
                        max_checkouts_per_worker=1,
                        request_timeout=max(self._startup, self._execute),
                    )
                )
                self._worker = await self._stack.enter_async_context(
                    pool.checkout(
                        limits={
                            "max_memory": self._memory,
                            "max_feed_duration_secs": self._execute,
                            "max_suspensions": 1024,
                        },
                        os_policy={"sleep": "call_host"},
                        assert_message_annotations=False,
                    )
                )
                await self._worker.feed_run(
                    SETUP,
                    inputs={
                        "_pmm_context": self._context,
                        "_pmm_output_chars": self._limit,
                        "_pmm_reserved": [
                            *self._tools,
                            "SHOW_VARS",
                            *sorted(_FORBIDDEN),
                            *keyword.kwlist,
                        ],
                    },
                )
                self._context = None
                self._active = True
                return self
        except BaseException:
            await self.close()
            raise

    async def __aexit__(self, *args):
        await self.close()

    async def close(self):
        self._active = False
        self._tools.clear()
        if self._running is not None and not self._running.done():
            self._running.cancel()
            with suppress(asyncio.CancelledError):
                await self._running
        async with _worker_errors():
            await self._stack.aclose()

    async def execute(self, code: str, *, deadline: float | None = None) -> Execution:
        """Run a cell. Absolute monotonic deadlines also bound time spent in tools."""
        if not self._active or self._running is not None:
            raise RuntimeError("expired or busy session")
        try:
            end = self._end if deadline is None else min(self._end, deadline)
            if end <= time.monotonic():
                raise TimeoutError("question deadline reached")
            async with _worker_errors(), asyncio.timeout(end - time.monotonic()):
                self._running = asyncio.create_task(self._run(code))
                return await self._running
        except BaseException:
            await self.close()
            raise
        finally:
            self._running = None

    async def _dispatch(self, state, output):
        name = state.function_name
        if state.is_os_function or state.object_id is not None or not self._active:
            return {"exception": PermissionError("external operation denied")}
        if name not in self._tools:
            return {"exception": NameError(f"name '{name}' is not defined")}
        try:
            args, kwargs = state.args, state.kwargs
            _check_data((args, kwargs))
            value = self._tools[name](*args, **kwargs)
            if inspect.isawaitable(value):
                value = await value
            _check_data(value)
            return {"return_value": value}
        except Exception:  # noqa: BLE001 - never forward provider exceptions
            # No service body, local path, endpoint or credential can enter a guest traceback.
            output.tool_errors.append(name)
            return {"exception": RuntimeError("tool failed")}

    async def _drive(self, src, output):
        # The runtime's feed clock excludes host waits. A second clock bounds
        # worker I/O and resume overhead while pausing only for a host callback.
        loop = asyncio.get_running_loop()
        async with asyncio.timeout(self._execute) as timer:
            state = await self._worker.feed_start(
                src,
                external_lookup=dict.fromkeys(self._tools, _placeholder),
                print_callback=output,
            )
            while not isinstance(state, MontyComplete):
                if isinstance(state, AsyncNameLookupSnapshot):
                    state = await state.resume_auto()
                elif isinstance(state, AsyncFunctionSnapshot):
                    remaining = timer.when() - loop.time()
                    if remaining <= 0:
                        raise TimeoutError("execution time limit")
                    timer.reschedule(None)
                    reply = await self._dispatch(state, output)
                    timer.reschedule(loop.time() + remaining)
                    state = await state.resume(reply)
                else:
                    raise PermissionError("unsupported suspension")

    async def _run(self, code):
        output = _Output(self._limit)
        error = None
        try:
            adapted, order = _validate(code)
            src = _turn(adapted, self._names, order)
        except (
            SyntaxError,
            ValueError,
            PermissionError,
            NotImplementedError,
            RecursionError,
        ) as exc:
            error = {
                "type": type(exc).__name__,
                "line": getattr(exc, "lineno", None),
                "syntax": isinstance(exc, SyntaxError),
            }
            output("stderr", f"\n{type(exc).__name__}: {exc}")
            return output.result(self._shown, None, error)
        try:
            await self._drive(src, output)
        except (MontyRuntimeError, MontySyntaxError) as problem:
            frames = problem.traceback()
            exc = problem.exception()
            if isinstance(exc, (TimeoutError, MemoryError)):
                raise
            line = source_line(frames, code, adapted)
            kind = type(exc).__name__
            error = {"type": kind, "line": line, "syntax": isinstance(exc, SyntaxError)}
            output("stderr", f"\n{kind}: {problem.display('msg')}")
        answer, oversized, self._names, self._shown = await self._worker.feed_run(
            METADATA, print_callback=output
        )
        if answer is not None and type(answer) is not str:
            raise ValueError("invalid submission")
        if oversized or (answer is not None and len(answer) > self._limit):
            answer = None
            error = {"type": "ValueError", "line": None, "syntax": False}
            output(
                "stderr",
                f"\nValueError: submit a shorter answer (max {self._limit} characters)",
            )
        return output.result(self._shown, answer, error)
