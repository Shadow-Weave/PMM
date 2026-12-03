import asyncio
import json
from dataclasses import replace
from contextlib import asynccontextmanager

import httpx
import pytest

from pmm import Agent, Settings, prompts
from pmm.root import TokenLedger
from pmm.sandbox import open_session


def repl(code):
    fence = chr(96) * 3
    return f"{fence}repl\n{code}\n{fence}"


def answer(agent, question, tmp_path):
    directory = tmp_path / "trace"
    value = asyncio.run(agent.answer(question, trace_dir=directory))
    return value, json.loads((directory / "trace.json").read_text())


def test_executed_first_block_captures_answer_at_ready(scripted_root, memory, question, fake_service, tmp_path):
    root = scripted_root([
        repl('answer["content"] = "A"\nanswer["ready"] = True\nanswer["content"] = "B"')
        + "\n" + repl('raise RuntimeError("dropped")')
    ])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel)
    result, trace = answer(agent, question, tmp_path)
    assert (result.letter, result.answer_matches, result.terminal, result.turns) == (
        "A", ["A"], "submitted", 1,
    )
    turn, = trace["turn_records"]
    assert turn["discarded_blocks"] == 1
    assert "dropped" not in turn["raw_output"]
    assert turn["observation"]["content"].startswith(
        "Only the first repl block was executed; 1 later blocks were discarded. "
        "Write one block per turn.\nREPL output:\n"
    )
    assert turn["observation_admitted"]


def test_empty_submission_runs_another_turn(scripted_root, memory, question, fake_service, tmp_path):
    root = scripted_root([
        repl('answer["ready"] = True'),
        repl('answer = {"ready": True, "content": "Square"}'),
    ])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel)
    result, trace = answer(agent, question, tmp_path)
    assert (result.letter, result.answer_matches, result.terminal, result.turns) == (
        "B", ["B"], "submitted", 2,
    )
    assert trace["turn_records"][0]["final_answer"] == ""


@pytest.mark.parametrize("reply,terminal,letter", [("b", "no_answer", None), ("12A, (B).", "forced", "B")])
def test_no_block_executes_nothing_then_forces(
    scripted_root, memory, question, fake_service, tmp_path, reply, terminal, letter,
):
    root = scripted_root(["plain text", reply])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel, settings=Settings(max_turns=1))
    result, trace = answer(agent, question, tmp_path)
    assert (result.terminal, result.letter, result.turns) == (terminal, letter, 1)
    assert result.answer_matches == ([letter] if letter else [])
    assert "observation" not in trace["turn_records"][0]
    assert trace["turn_records"][1]["forced"]
    assert root.requests[1][1] == 64
    initial = scripted_root.tokenizer.decode(root.requests[0][0])
    assert prompts.LAST_TURN in initial


def test_observation_preserves_execution_error_and_truncates_body(
    scripted_root, memory, question, fake_service, tmp_path,
):
    root = scripted_root([repl('raise ValueError("example")'), "A"])
    agent = Agent(
        root, memory=memory, submodel=fake_service.submodel,
        settings=Settings(max_turns=1, obs_chars=8),
    )
    result, trace = answer(agent, question, tmp_path)
    turn = trace["turn_records"][0]
    assert result.terminal == "forced"
    assert turn["exception"] == {"type": "ValueError", "line": 1, "syntax": False}
    assert "ValueError: example" in turn["raw_output"]
    body = turn["raw_output"]
    assert turn["observation"]["content"] == (
        "REPL output:\n" + body[:8] + f"... + [{len(body) - 8} chars...]"
    )


def test_all_budget_checks_and_reservations(
    scripted_root, memory, question, fake_service, tmp_path, monkeypatch,
):
    phases = []
    require = TokenLedger.require

    def record(ledger, needed, budget, turn, phase):
        phases.append(phase)
        require(ledger, needed, budget, turn, phase)

    monkeypatch.setattr(TokenLedger, "require", record)
    root = scripted_root([repl("print(1)"), "B"])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel, settings=Settings(max_turns=1))
    result, _ = answer(agent, question, tmp_path)
    assert result.terminal == "forced"
    assert phases == [
        "initial_prompt", "turn_prompt", "generation_prefix", "response", "observation",
        "forced_prompt", "generation_prefix", "response",
    ]


@pytest.mark.parametrize(
    "phase", ["initial_prompt", "turn_prompt", "response", "observation", "admitted_observation"],
)
def test_budget_boundaries(scripted_root, memory, question, fake_service, tmp_path, phase):
    settings = Settings(max_turns=1)
    root = scripted_root(["no block", "A"])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel, settings=settings)
    _, baseline = answer(agent, question, tmp_path)
    ledger = TokenLedger(agent._codec)
    for message in baseline["messages"][:3]:
        ledger.message(message)
    forced = prompts.forced_message(settings.max_turns, question.options)
    reserve = ledger.reserve(forced, settings.forced_max_new_tokens)
    bare = ledger.length + reserve + len(ledger.prefix) + len(ledger.ending)
    first_turn = len(ledger.message_ids(prompts.turn_message(1, 1)))
    if phase == "initial_prompt":
        budget = bare
        root = scripted_root([])
    elif phase == "turn_prompt":
        budget = bare + 1
        root = scripted_root([])
    elif phase == "response":
        budget = bare + first_turn + 1
        root = scripted_root(["x" * (reserve + 2)])
    else:
        size = 1000 if phase == "observation" else 15
        cell = repl(f'print("x" * {size})\nanswer["content"] = "A"\nanswer["ready"] = True')
        budget = bare + first_turn + len(root.tokenizer.encode(cell))
        root = scripted_root([cell])
    agent = Agent(
        root, memory=memory, submodel=fake_service.submodel,
        settings=replace(settings, total_tokens=budget),
    )
    result, trace = answer(agent, question, tmp_path)
    if phase == "admitted_observation":
        assert (result.terminal, result.letter, result.answer_matches) == ("submitted", "A", ["A"])
        assert trace["turn_records"][0]["observation_admitted"]
        return
    assert (result.terminal, result.letter, result.answer_matches) == ("over_budget", None, [])
    assert trace["budget_stop"]["phase"] == phase
    if phase == "response":
        assert root.requests[0][1] == 1
    if phase == "observation":
        turn = trace["turn_records"][0]
        assert turn["final_answer"] == "A" and not turn["observation_admitted"]
        assert turn["observation"] not in trace["messages"]


def test_root_error_reports_only_type_and_stage(scripted_root, memory, question, fake_service):
    root = scripted_root([httpx.ConnectError("private payload")])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel)
    result = asyncio.run(agent.answer(question))
    assert (result.terminal, result.error, result.transport_error) == ("error", "root: ConnectError", True)


def test_worker_execute_deadline(scripted_root, memory, question, fake_service):
    root = scripted_root([repl("import time\ntime.sleep(5)")])
    agent = Agent(
        root, memory=memory, submodel=fake_service.submodel, settings=Settings(execute_s=0.25),
    )
    result = asyncio.run(agent.answer(question))
    assert (result.terminal, result.error, result.transport_error) == (
        "error", "execute: TimeoutError", False,
    )


def test_cancel_propagates_through_real_worker(memory, question, fake_service, scripted_root):
    class BlockingRoot:
        tokenizer = scripted_root.tokenizer

        async def generate(self, ids, maximum, deadline):
            started.set()
            await asyncio.Future()

    async def run():
        agent = Agent(BlockingRoot(), memory=memory, submodel=fake_service.submodel)
        task = asyncio.create_task(agent.answer(question))
        await asyncio.wait_for(started.wait(), timeout=10)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    started = asyncio.Event()
    asyncio.run(run())


def test_cleanup_failure_does_not_change_answer(
    scripted_root, memory, question, fake_service, tmp_path, monkeypatch,
):
    @asynccontextmanager
    async def fail_after_close(*args, **kwargs):
        async with open_session(*args, **kwargs) as session:
            yield session
        raise RuntimeError("private payload")

    monkeypatch.setattr("pmm.agent.open_session", fail_after_close)
    root = scripted_root([repl('answer["content"] = "A"\nanswer["ready"] = True')])
    agent = Agent(root, memory=memory, submodel=fake_service.submodel)
    result, trace = answer(agent, question, tmp_path)
    assert (result.terminal, result.letter, result.error) == ("submitted", "A", None)
    assert trace["cleanup_error"] == "cleanup: RuntimeError"
