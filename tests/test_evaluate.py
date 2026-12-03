import asyncio
from collections import Counter
from dataclasses import replace
import json
from types import SimpleNamespace

import pytest

from pmm import Answer, Settings, Submodel
from pmm.evaluate import evaluate, load_questions


class Agent:
    def __init__(self, memory, replies):
        self.memory = memory
        self.replies = replies
        self.calls = []
        self.root = SimpleNamespace(model_path="synthetic-model", url="http://localhost")
        self.submodel = Submodel("http://localhost:22000")
        self.settings = Settings()

    async def answer(self, question):
        self.calls.append(question.qid)
        reply = self.replies[question.qid].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return reply


@pytest.fixture
def ready(memory, monkeypatch):
    ready_calls = []

    async def health(agent):
        ready_calls.append(agent)

    clip, = memory.clips("synthetic")
    clip.path.parent.mkdir(parents=True)
    clip.path.touch()
    monkeypatch.setattr("pmm.evaluate._wait_ready", health)
    monkeypatch.setattr("pmm.evaluate.RETRY_DELAY_S", 0)
    return ready_calls


def read(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def test_resume_skips_completed_and_truncates_partial_line(tmp_path, memory, question, ready):
    other = replace(question, qid="other")
    path = tmp_path / "run"
    questions = [question, other]
    labels = {q.qid: "A" for q in questions}
    agent = Agent(memory, {question.qid: [Answer("A", ["A"], "submitted", 2)],
                           other.qid: [RuntimeError("synthetic interruption")]})
    with pytest.raises(ExceptionGroup):
        asyncio.run(evaluate(questions, labels, agent, path, concurrency=1))
    summary, = read(path / "summary.json")
    assert summary["n"] == 2 and summary["accuracy"] == 0.5
    assert summary["terminals"] == {"missing": 1, "submitted": 1}
    with (path / "results.jsonl").open("ab") as stream:
        stream.write(b'{"qid":"other"')
    next_agent = Agent(memory, {other.qid: [Answer("A", ["A"], "forced", 20)]})
    final = asyncio.run(evaluate(questions, labels, next_agent, path, concurrency=1))
    assert next_agent.calls == [other.qid]
    assert final["accuracy"] == 1.0 and len(read(path / "results.jsonl")) == 2
    assert len(ready) == 2


def test_resume_rejects_changed_identity(tmp_path, memory, question, ready):
    path = tmp_path / "run"
    labels = {question.qid: "A"}
    original = Agent(memory, {question.qid: [Answer("A", ["A"], "submitted", 1)]})
    asyncio.run(evaluate([question], labels, original, path))
    other = Agent(memory, {})
    other.settings = replace(other.settings, max_turns=7)
    with pytest.raises(ValueError, match="identity differs"):
        asyncio.run(evaluate([question], labels, other, path))
    assert not other.calls and len(ready) == 1
    manifest, = read(path / "run.json")
    assert manifest["qids"] == [question.qid] and "input_sha256" in manifest
    assert "labels" not in manifest


def test_retries_count_latest_and_exclude_unavailable_video(tmp_path, memory, question, ready):
    cases = [
        replace(question, qid=qid, video_id="missing" if qid == "unavailable" else question.video_id)
        for qid in ("recover", "exhaust", "ordinary", "budget", "forced", "unavailable")
    ]
    error = Answer(None, [], "error", 0, "root: ConnectError", transport_error=True)
    agent = Agent(memory, {
        "recover": [error, Answer("B", ["B"], "submitted", 1)],
        "exhaust": [error] * 4,
        "ordinary": [Answer(None, [], "error", 0, "root: ValueError")],
        "budget": [Answer("B", ["B"], "over_budget", 1)],
        "forced": [Answer("B", ["B"], "forced", 20)],
    })
    out = tmp_path / "run"
    labels = {q.qid: "B" for q in cases}
    summary = asyncio.run(evaluate(cases, labels, agent, out, concurrency=2))
    assert Counter(agent.calls) == {"recover": 2, "exhaust": 4, "ordinary": 1, "budget": 1, "forced": 1}
    assert summary["n"] == 5 and summary["correct"] == 2 and summary["accuracy"] == 0.4
    assert summary["unavailable"] == 1
    assert summary["terminals"] == {"error": 2, "forced": 1, "over_budget": 1, "submitted": 1}
    records = read(out / "results.jsonl")
    assert [r["attempt"] for r in records if r["qid"] == "exhaust"] == [1, 2, 3, 4]
    assert all(not r["correct"] for r in records if r["qid"] == "exhaust")
    resume = Agent(memory, {})
    assert asyncio.run(evaluate(cases, labels, resume, out))["accuracy"] == 0.4
    assert not resume.calls and len(ready) == 1


def test_resume_reenters_pending_transport_retry(tmp_path, memory, question, ready, monkeypatch):
    error = Answer(None, [], "error", 0, "root: ConnectError", transport_error=True)
    out = tmp_path / "run"
    labels = {question.qid: "A"}
    agent = Agent(memory, {question.qid: [error, RuntimeError("synthetic interruption")]})
    with pytest.raises(ExceptionGroup):
        asyncio.run(evaluate([question], labels, agent, out))
    recovered = Agent(memory, {question.qid: [Answer("A", ["A"], "submitted", 1)]})
    assert asyncio.run(evaluate([question], labels, recovered, out))["correct"] == 1
    assert [row["attempt"] for row in read(out / "results.jsonl")] == [1, 2]


def test_load_questions_keeps_option_order_and_reports_line_number(tmp_path):
    path = tmp_path / "questions.jsonl"
    row = {"qid": "one", "video_id": "synthetic", "question": "What shape?",
           "options": {"B": "Square", "A": "Circle"}, "answer": "B", "query_time": 1.25}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    questions, labels = load_questions(path)
    assert list(questions[0].options) == ["B", "A"]
    assert questions[0].query_time == 1.25 and labels == {"one": "B"}
    path.write_text(json.dumps({**row, "answer": "AB"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="line 1"):
        load_questions(path)
