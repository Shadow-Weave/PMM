"""Evaluate an admitted set of questions and resume a matching run."""

import asyncio
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time

from ._io import write_json
from .agent import Agent, Question
from .scoring import letters

DEFAULT_CONCURRENCY = 16
TRANSPORT_RETRIES = 3
RETRY_DELAY_S = 5


def load_questions(path: Path) -> tuple[list[Question], dict[str, str]]:
    questions, labels = [], {}
    with Path(path).open(encoding="utf-8") as source:
        for number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
                qid = value["qid"]
                if not isinstance(qid, str) or not qid or qid in labels:
                    raise ValueError("Invalid or duplicate question identifier")
                if value["answer"] not in tuple(letters(value["options"])):
                    raise ValueError("Answer is outside the option alphabet")
                question = Question(
                    qid, value["video_id"], value["question"], value["options"],
                    value.get("query_time"),
                )
            except (KeyError, ValueError, TypeError):
                raise ValueError(f"Invalid evaluation question on line {number}") from None
            questions.append(question)
            labels[qid] = value["answer"]
    return questions, labels


def available_questions(questions, memory):
    videos = {}
    for question in questions:
        video = question.video_id
        if video not in videos:
            try:
                clips = memory.clips(video)
            except FileNotFoundError:
                clips = []
            videos[video] = bool(clips) and all(
                clip.path.is_file() and os.access(clip.path, os.R_OK) for clip in clips
            )
    return [question for question in questions if videos[question.video_id]]


async def _wait_ready(agent):
    import httpx

    async with httpx.AsyncClient(trust_env=False) as client:
        async def root_ready():
            try:
                response = await client.get(agent.root.url + "/health", timeout=30)
                return response.is_success
            except httpx.HTTPError:
                return False

        async def submodel_ready():
            try:
                response = await client.post(
                    agent.submodel.endpoint + "/chat/completions",
                    json={
                        "model": agent.submodel.model,
                        "messages": [{"role": "user", "content": "Reply OK."}],
                        "max_tokens": 1,
                        "temperature": 0,
                        "chat_template_kwargs": {"enable_thinking": False},
                    },
                    timeout=httpx.Timeout(30, connect=5),
                )
                return response.is_success and bool(response.json().get("choices"))
            except (httpx.HTTPError, ValueError, AttributeError):
                return False

        async with asyncio.timeout(agent.settings.question_s):
            while not all(await asyncio.gather(root_ready(), submodel_ready())):
                await asyncio.sleep(1)


def _can_retry(row):
    return (
        row["terminal"] == "error" and row["transport_error"]
        and row["attempt"] <= TRANSPORT_RETRIES
    )


def _resume(stream, planned):
    latest = {}
    stream.seek(0)
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b"\n"):
            stream.truncate(position)
            break
        try:
            row = json.loads(line)
            qid = row["qid"]
            previous = latest.get(qid)
            expected = previous["attempt"] + 1 if previous else 1
            if (
                qid not in planned or row["attempt"] != expected
                or (previous and not _can_retry(previous))
            ):
                raise ValueError("Unexpected result attempt")
            _can_retry(row)
        except (KeyError, TypeError, ValueError):
            raise ValueError("Invalid evaluation result record") from None
        latest[qid] = row
    return latest


async def evaluate(
    questions: list[Question], labels: dict[str, str], agent: Agent, out: Path,
    *, concurrency: int = DEFAULT_CONCURRENCY,
) -> dict:
    """Run available questions and retain each transport-error attempt."""
    qids = [question.qid for question in questions]
    if concurrency < 1:
        raise ValueError("Concurrency must be positive")
    if len(qids) != len(set(qids)) or set(labels) != set(qids):
        raise ValueError("Question IDs and labels must match exactly")
    planned = {question.qid: question for question in available_questions(questions, agent.memory)}
    inputs = hashlib.sha256()
    for question in planned.values():
        inputs.update(json.dumps([asdict(question), labels[question.qid]], allow_nan=False).encode())
        inputs.update(b"\n")
    identity = {
        "root_model": agent.root.model_path,
        "submodel": asdict(agent.submodel),
        "settings": asdict(agent.settings),
        "memory_dir": str(agent.memory.memory_dir),
        "videos_dir": str(agent.memory.videos_dir),
        "qids": qids,
        "planned_qids": list(planned),
        "input_sha256": inputs.hexdigest(),
    }
    # Compare the same JSON types that the manifest stores.
    identity = json.loads(json.dumps(identity, allow_nan=False))
    out = Path(out)
    out.mkdir(mode=0o700, parents=True, exist_ok=True)
    with (out / ".run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        run_path = out / "run.json"
        results_path = out / "results.jsonl"
        if run_path.exists():
            if json.loads(run_path.read_bytes()) != identity:
                raise ValueError("Evaluation run identity differs")
        else:
            if results_path.exists():
                raise ValueError("Evaluation results have no run identity")
            write_json(run_path, identity)

        with results_path.open("a+b") as stream:
            latest = _resume(stream, planned)

            async def batch(batch_qids):
                items = iter(batch_qids)

                async def worker():
                    for qid in items:
                        result = await agent.answer(planned[qid])
                        previous = latest.get(qid)
                        row = {
                            "qid": qid,
                            "letter": result.letter,
                            "answer_matches": result.answer_matches,
                            "terminal": result.terminal,
                            "turns": result.turns,
                            "correct": (
                                result.terminal in {"submitted", "forced"}
                                and labels[qid] in result.answer_matches
                            ),
                            "attempt": previous["attempt"] + 1 if previous else 1,
                            "transport_error": result.transport_error,
                        }
                        stream.write(json.dumps(row, allow_nan=False).encode() + b"\n")
                        stream.flush()
                        latest[qid] = row

                async with asyncio.TaskGroup() as group:
                    for _ in range(min(concurrency, len(batch_qids))):
                        group.create_task(worker())

            def pending_retries():
                return [qid for qid in planned if qid in latest and _can_retry(latest[qid])]

            pending = [qid for qid in planned if qid not in latest or _can_retry(latest[qid])]
            started = None
            try:
                if pending:
                    await _wait_ready(agent)
                    started = time.monotonic()
                    await batch(pending)
                    while retries := pending_retries():
                        await asyncio.sleep(RETRY_DELAY_S)
                        await batch(retries)
            finally:
                counts = Counter(
                    latest[qid]["terminal"] if qid in latest else "missing" for qid in planned
                )
                correct = sum(row["correct"] for row in latest.values())
                summary = {
                    "n": len(planned),
                    "unavailable": len(questions) - len(planned),
                    "correct": correct,
                    "accuracy": correct / len(planned) if planned else None,
                    "terminals": dict(sorted(counts.items())),
                    "elapsed_s": time.monotonic() - started if started is not None else 0.0,
                }
                write_json(out / "summary.json", summary)
    return summary
