"""Handwritten guests and local fixtures for the SDK execution boundary."""

import asyncio
import sysconfig
import time
from importlib.metadata import distribution

import pytest
from pmm_video.isolated import MontySession, _turn, _validate

MEMORY = {
    "asr": [
        {"text": "蓝色 blue", "source": "B", "t0": 120, "t1": 130},
        {"text": "green", "source": "A", "t0": 120, "t1": 130},
    ]
}


def test_multiline_literals_survive_cell_wrapping():
    async def run():
        async with MontySession({}, {"llm_query": lambda text: text}) as s:
            result = await s.execute(
                'word = "第二行"\n'
                "if word:\n"
                '    value = llm_query(f"""a\n{word}\n  tail\n""")\n'
                '    answer["content"] = f"""{value}end\n!"""\n'
                '    answer["ready"] = True'
            )
            assert result.exception is None
            assert result.final_answer == "a\n第二行\n  tail\nend\n!"
            assert (await s.execute('print("""a\nb""")')).stdout == "a\nb\n"

    asyncio.run(run())


@pytest.mark.parametrize(
    "code",
    [
        "def locals(): pass",
        "async def _pmm_alias(): pass",
        "class eval: pass",
        "try:\n    pass\nexcept ValueError as locals:\n    pass",
        "try:\n    pass\nexcept ValueError as _pmm_saved:\n    pass",
        "from math import sin as locals",
        "import math as globals",
        "def f(*, locals): pass",
        "lambda **_pmm_reserved: None",
        "match data:\n    case [*locals]: pass",
        "match data:\n    case {'a': x, **_pmm_vars}: pass",
        "match data:\n    case locals: pass",
        "def inner():\n    nonlocal locals",
    ],
)
def test_cell_rejects_reserved_bindings(code):
    with pytest.raises(PermissionError):
        _validate(code)


@pytest.mark.parametrize(
    "name", ["two words", "return", "locals", "_pmm_x", "a,b", "1", "ｅｖａｌ"]
)
def test_cell_checks_restored_parameter_names(name):
    with pytest.raises((PermissionError, ValueError)):
        _turn("pass", ["answer", name], ())


def test_invalid_bindings_and_long_answers_allow_correction():
    async def run():
        async with MontySession({}, {}, output_chars=128) as s:
            await s.execute("计数=2")
            bad = await s.execute("def locals(): return {}")
            assert bad.exception["type"] == "PermissionError"
            assert (await s.execute("print(计数)")).stdout == "2\n"
            large = await s.execute("answer['content']='x'*129\nanswer['ready']=True")
            assert large.final_answer is None and large.exception
            assert "shorter" in large.stderr and "x" * 129 not in large.stderr
            assert (await s.execute("pass")).final_answer is None
            ok = await s.execute("answer['content']='y'*128\nanswer['ready']=True")
            assert ok.final_answer == "y" * 128

    asyncio.run(run())


def test_worker_setup_memory_exhaustion_is_normalized():
    async def run():
        with pytest.raises(MemoryError, match="resource limit"):
            async with MontySession({"large": "a" * 200_000}, {}, max_memory=65_000):
                pytest.fail("The input exceeds the worker memory limit")

    asyncio.run(run())


def test_user_runtime_when_environment_scripts_lack_monty(tmp_path, monkeypatch):
    runtime = distribution("pydantic-monty-runtime")
    (binary,) = [p.locate() for p in runtime.files if p.name in {"monty", "monty.exe"}]
    assert binary.is_file()
    monkeypatch.setenv("MONTY_BIN", str(tmp_path / "missing"))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(
        sysconfig,
        "get_path",
        lambda name, scheme=None: str(binary.parent if scheme else tmp_path),
    )

    async def run():
        async with MontySession({}, {}) as s:
            assert (await s.execute("print(2+3)")).stdout == "5\n"

    asyncio.run(run())


def test_persistent_search_and_submission():
    async def run():
        async with MontySession(MEMORY, {}) as session:
            first = await session.execute("""import re, json, math
from collections import Counter
from itertools import chain
import datetime, statistics
def words(row):
    return re.findall(r'蓝色|blue', row['text'], re.I)
hits = [r for r in context['asr'] if words(r)]
print(len(hits), sorted(Counter(chain.from_iterable(map(words, hits))).items()))
print(json.loads('[1]'), math.floor(1.5), statistics.mean([1,3]), datetime.timedelta(seconds=60))
""")
            assert first.exception is None
            assert first.stdout == "1 [('blue', 1), ('蓝色', 1)]\n[1] 1 2 0:01:00\n"
            result = await session.execute("""print(words(hits[0]))
answer["content"] = "A"
answer["ready"] = True
answer["content"] = "B" """)
            assert result.final_answer == "A"
            assert result.stdout == "['蓝色', 'blue']\n"
            assert (await session.execute("answer['ready'] = 1")).final_answer == "B"
            assert (
                await session.execute("answer['content'] = 'C'")
            ).final_answer is None
            alias = await session.execute("""a=answer
a['ready']=True
a['content']='D'
a['ready']=True""")
            assert alias.final_answer == "D"
            assert (
                await session.execute("answer.update({'ready':1})")
            ).final_answer is None
            rebound = await session.execute("answer={'ready':True,'content':'E'}")
            assert rebound.final_answer == "E"
            assert (await session.execute("answer['ready']=True")).final_answer == "E"

    asyncio.run(run())


def test_an_exception_commits_only_shared_mutations_and_ready_signal():
    async def run():
        async with MontySession(MEMORY, {}) as session:
            assert (await session.execute("answer['ready']=True")).final_answer == ""
            await session.execute("old = [1]")
            result = await session.execute("""new = 1
old.append(2)
old = []
answer['content'] = 'A'
answer['ready'] = True
raise ValueError('example')""")
            assert result.final_answer == "A"
            assert result.exception == {
                "type": "ValueError",
                "line": 6,
                "syntax": False,
            }
            assert result.stderr == "\nValueError: example"
            assert "new" not in result.formatted_output
            check = await session.execute("print(old)\nprint(new)")
            assert check.stdout == "[1, 2]\n"
            assert check.exception == {"type": "NameError", "line": 2, "syntax": False}
            assert check.final_answer is None
            assert (
                await session.execute("answer={'ready':1}\n1/0")
            ).final_answer is None
            assert (
                await session.execute("print(answer)")
            ).stdout == "{'content': 'A', 'ready': True}\n"
            assert (await session.execute("if True print(1)")).exception["syntax"]
            assert (await session.execute("missing_function()")).exception[
                "type"
            ] == "NameError"
            assert (await session.execute("print(1)")).stdout == "1\n"

    asyncio.run(run())


def test_reserved_names_snapshot_and_output():
    async def run():
        async with MontySession(MEMORY, {"llm_query": lambda x: x}) as s:
            assert (await s.execute("42")).formatted_output == (
                "REPL variables: ['answer', 'context_0', 'context']\n"
            )
            await s.execute(
                "context['asr'].clear()\ncontext=5\nllm_query=0\nanswer=0\nSHOW_VARS=0"
            )
            result = await s.execute(
                "print(context is context_0,len(context['asr']),llm_query('q'))"
            )
            assert result.stdout == "True 0 q\n"
            assert (await s.execute("print(SHOW_VARS())")).stdout == (
                "Available variables: {'json': 'module', 'context_0': 'dict', 'context': 'dict'}\n"
            )
            result = await s.execute(
                "import sys\nprint('a')\nprint('b',file=sys.stderr)"
            )
            assert result.formatted_output.startswith(
                "\na\n\n\n\nb\n\n\nREPL variables:"
            )
            long = await s.execute("print('蓝' * 25001)")
            assert long.truncated and len(long.formatted_output) < 20000
            assert long.formatted_output.endswith("... + [5256 chars...]")
        assert len(MEMORY["asr"]) == 2
        async with MontySession(MEMORY, {}) as fresh:
            assert (
                await fresh.execute("print(context['asr'][0]['source'])")
            ).stdout == "B\n"
            assert (await fresh.execute("print(sys.stderr)")).exception[
                "type"
            ] == "NameError"

    asyncio.run(run())


def test_callbacks_and_aliases_are_scoped_to_one_session():
    async def run():
        calls = []

        async def see(t0, t1, question, source=None):
            calls.append((source, t0, t1, question))
            return "read"

        async def batch(requests):
            return ["ok", "[see error] source", "ok"] if len(requests) == 3 else []

        tools = {
            "see": see,
            "see_batched": batch,
            "llm_query": lambda prompt: "text " + prompt,
            "llm_query_batched": lambda prompts: list(reversed(prompts)),
            "unauthorized": lambda: calls.append("untrusted"),
        }
        async with MontySession(MEMORY, tools) as s:
            await s.execute("v=see\nx=rlm_query")
            result = await s.execute("""print(v(120,130,'q',source=context['asr'][0]['source']))
print(see_batched([(1,2,'a','B'),(1,2,'b'),(1,2,'c','A')]))
print(x('q'),rlm_query_batched(prompts=['a','b']))""")
            assert (
                result.stdout
                == "read\n['ok', '[see error] source', 'ok']\ntext q ['b', 'a']\n"
            )
            assert (await s.execute("unauthorized()")).exception["type"] == "NameError"
            assert calls == [("B", 120, 130, "q")]
        with pytest.raises(RuntimeError):
            await s.execute("v(1,2,'old')")
        async with MontySession(MEMORY, tools) as fresh:
            assert (await fresh.execute("v(1,2,'old')")).exception[
                "type"
            ] == "NameError"
            assert calls == [("B", 120, 130, "q")]

    asyncio.run(run())


def test_permission_errors_and_tool_failure_do_not_expose_secrets(
    monkeypatch, tmp_path
):
    marker = "synthetic-private-credential"
    monkeypatch.setenv("ONLY_SYNTHETIC_KEY", marker)
    monkeypatch.setenv("MONTY_BIN", str(tmp_path / "unused"))
    file = tmp_path / "fixture"
    file.write_text(marker)

    async def run():
        def fail(*args):
            raise RuntimeError(marker)

        async with MontySession(MEMORY, {"see": fail}) as s:
            for code in [
                "import os\nprint(os.getenv('ONLY_SYNTHETIC_KEY'))",
                "import subprocess",
                "from socket import socket",
                "import pathlib",
                f"open({str(file)!r})",
                "__import__('os')",
                "exec('1')",
                "eval('1')",
                "print(_pmm_saved)",
            ]:
                result = await s.execute(code)
                assert result.exception["type"] == "PermissionError"
                assert marker not in repr(result)
            result = await s.execute("see(120,130,'q')")
            assert result.tool_errors == ("see",)
            assert result.exception["type"] == "RuntimeError"
            assert marker not in repr(result)
            assert not (await s.execute("print('ok')")).tool_errors

    asyncio.run(run())


def test_tool_wait_is_charged_only_to_whole_question_deadline():
    async def run():
        finished = asyncio.Event()

        async def delayed(prompt):
            try:
                await asyncio.sleep(0.2)
                return prompt
            finally:
                finished.set()

        async with MontySession(
            MEMORY, {"llm_query": delayed}, execute_s=0.1, question_s=3
        ) as s:
            result = await s.execute("print(llm_query('ok'))")
            assert result.stdout == "ok\n"
            finished.clear()
            with pytest.raises(TimeoutError):
                await s.execute("llm_query('late')", deadline=time.monotonic() + 0.06)
            assert finished.is_set()
            with pytest.raises(RuntimeError):
                await s.execute("print(1)")

    asyncio.run(run())


def test_cancel_during_host_request_reaps_task_and_forgets_state():
    async def run():
        active = asyncio.Event()

        async def block(prompt):
            active.set()
            try:
                await asyncio.Event().wait()
            finally:
                active.clear()

        async with MontySession(MEMORY, {"llm_query": block}) as s:
            await s.execute("previous=42")
            pending = asyncio.create_task(s.execute("llm_query('wait')"))
            await asyncio.wait_for(active.wait(), timeout=2)
            with pytest.raises(RuntimeError):
                await s.execute("print('busy')")
            pending.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending
            assert not active.is_set()
            with pytest.raises(RuntimeError):
                await s.execute("print(previous)")
        async with MontySession(MEMORY, {}) as fresh:
            assert (await fresh.execute("print(previous)")).exception[
                "type"
            ] == "NameError"

    asyncio.run(run())


@pytest.mark.parametrize(
    ("code", "limit", "kind"),
    [
        ("while True: pass", {"execute_s": 0.1}, TimeoutError),
        ("x='x'*(32*1024**2)", {"max_memory": 4 * 1024**2}, MemoryError),
    ],
)
def test_resource_limit_discards_worker(code, limit, kind):
    async def run():
        async with MontySession(MEMORY, {}, **limit) as s:
            with pytest.raises(kind):
                await s.execute(code)
            with pytest.raises(RuntimeError):
                await s.execute("print(1)")
        async with MontySession(MEMORY, {}) as s:
            assert (await s.execute("print(1)")).stdout == "1\n"

    asyncio.run(run())


def test_only_streams_are_exposed_on_sys():
    async def run():
        async with MontySession(MEMORY, {}) as s:
            for code in (
                "import sys\nprint(sys.argv)",
                "import sys as other",
                "from sys import argv",
                "import sys\nprint(getattr(sys,'argv'))",
                "import sys\nref=sys",
                "import sys\nsys.stderr=1",
            ):
                assert (await s.execute(code)).exception["type"] == "PermissionError"
            result = await s.execute(
                "from sys import stderr\nprint('warning',file=stderr)"
            )
            assert result.stderr == "warning\n"
            result = await s.execute("import sys\nprint('normal',file=sys.stdout)")
            assert result.stdout == "normal\n"

    asyncio.run(run())


def test_compiled_patterns_closures_and_variable_order():
    async def run():
        async with MontySession(MEMORY, {}) as s:
            result = await s.execute("""import re
keyword = 'blue'
count = 0
def match(text):
    return re.compile(re.escape(keyword), re.IGNORECASE).search(text) is not None
for row in context['asr']:
    count += int(match(row['text']))
print(count)""")
            assert result.stdout == "1\n"
            assert result.formatted_output.endswith("'keyword', 'count', 'row']\n")
            assert (await s.execute("print(match('Blue'))")).stdout == "True\n"
            assert (await s.execute("return None")).exception["syntax"]
            assert (await s.execute("def g(): yield 1")).exception[
                "type"
            ] == "NotImplementedError"

    asyncio.run(run())


@pytest.mark.parametrize(
    "cell,expected,calls",
    [
        ("print(next(see(i) for i in range(5) if i > 1))", "2", [2]),
        ("print(next((see(i) for i in []), 'empty'))", "empty", []),
        ("print(next((see(i) for i in range(3)), see(9)))", "0", [9, 0]),
        ("print(any(see(i) for i in range(5)))", "True", [0, 1]),
        ("print(all(see(i) for i in [1, 0, 2]))", "False", [1, 0]),
        ("print(any(map(lambda i: see(i), [1, 2])))", "True", [1]),
        ("print(any(1 / i for i in [1, 0]))", "True", []),
        ("print(all(False if i else 1 / i for i in [1, 0]))", "False", []),
        ("print(sum(n for _, n in enumerate([1, 2, 3])))", "6", []),
        ("print(','.join(str(n) for n in range(3)))", "0,1,2", []),
        ("print(any(see(10*i+j) for i in [2, 3] for j in [0, 1] if j))", "True", [21]),
        ("for x in (see(i) for i in range(3)):\n    print(x)\n    break", "0", [0]),
        ("print([see(i) for i in range(3)])", "[0, 1, 2]", [0, 1, 2]),
        ("any = lambda it: 9\nprint(any(see(i) for i in range(5)))", "9", []),
    ],
)
def test_generator_expressions_only_dispatch_consumed_calls(cell, expected, calls):
    seen = []

    async def see(i):
        seen.append(i)
        return i

    async def run():
        async with MontySession({}, {"see": see}) as session:
            result = await session.execute(cell)
            assert result.exception is None
            assert result.stdout == expected + "\n"
            assert seen == calls

    asyncio.run(run())


def test_generator_lifetime_across_turns():
    calls = []

    def see(i):
        calls.append(i)
        return i

    async def run():
        async with MontySession({}, {"see": see}) as session:
            await session.execute("alias = see\ndef lookup(n): return alias(n)")
            pending = await session.execute("saved = (lookup(n) for n in [1, 2])")
            assert pending.exception is None and not calls
            assert (await session.execute("print(any(saved))")).stdout == "True\n"
            assert calls == [1]
            final = await session.execute("print(next(saved), next(saved, 'done'))")
            assert final.stdout == "2 done\n" and calls == [1, 2]
            broken = await session.execute("g = (1/x for x in [0, 1])")
            assert broken.exception is None
            assert (await session.execute("next(g)")).exception[
                "type"
            ] == "ZeroDivisionError"
            assert (
                await session.execute("print(next(g, 'closed'))")
            ).stdout == "closed\n"
            denied = await session.execute("any((v := see(x)) for x in [3, 4])")
            assert denied.exception["type"] == "NotImplementedError"
            assert calls == [1, 2]

    asyncio.run(run())


def test_generator_closures_do_not_capture_the_wrong_lookup_target():
    async def run():
        calls = []
        async with MontySession({}, {"see": calls.append}) as session:
            for code in (
                "items = list(lambda: see(i) for i in range(2))",
                "groups = list((see(i+j) for j in range(2)) for i in range(3))",
                "fs=[]\nitems=list(i for i in range(2) if fs.append(lambda:see(i)) is None)",
                "fs=[]\nitems=list(j for i in [1,2] for j in (fs.append(lambda:see(i)) or [i]))",
                "items=list(lambda fn=(lambda i:i):see(i) for i in range(3))",
            ):
                blocked = await session.execute(code)
                assert blocked.exception["type"] == "NotImplementedError"
                assert not calls
            bound = await session.execute(
                "items = list(lambda i=i: i for i in range(3))\nprint([f() for f in items])"
            )
            assert bound.stdout == "[0, 1, 2]\n"
            nested = await session.execute(
                "print(sum(any(s in rec for s in ['a', 'b']) for rec in ['xa', 'c', 'bb']))"
            )
            assert nested.stdout == "2\n"
            shadowed = await session.execute(
                "any=lambda x:x\nprint(list(any(see(i) for j in [1]) for i in [0,1]))"
            )
            assert shadowed.exception["type"] == "NotImplementedError" and not calls
            bad = await session.execute("# input\n\nprint(any(1/i for i in [0]))")
            assert bad.exception == {
                "type": "ZeroDivisionError",
                "line": 3,
                "syntax": False,
            }

    asyncio.run(run())
