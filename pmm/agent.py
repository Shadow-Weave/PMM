"""Run the PMM question loop against a token Root and one REPL worker."""

import asyncio
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path

from . import prompts
from .memory_store import MemoryStore
from .root import BudgetExceeded, Codec, Root, TokenLedger
from .sandbox import open_session
from .scoring import extract_letter, is_correct, letters
from .tools import Submodel

_TRANSPORT_ERRORS = {
    "ConnectionError",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "ReadError",
    "RemoteProtocolError",
    "ServerDisconnectedError",
}


@dataclass(frozen=True)
class Question:
    qid: str
    video_id: str
    question: str
    options: dict[str, str]
    query_time: float | None = None

    def __post_init__(self):
        letters(self.options)
        if not all(isinstance(value, str) for value in self.options.values()):
            raise ValueError("Option contents must be text")


@dataclass(frozen=True)
class Settings:
    max_turns: int = 20
    obs_chars: int = 20000
    total_tokens: int = 65536
    turn_max_new_tokens: int = 4096
    forced_max_new_tokens: int = 64
    startup_s: float = 120
    execute_s: float = 300
    question_s: float = 600

    def __post_init__(self):
        if min(
            self.max_turns, self.obs_chars, self.total_tokens, self.turn_max_new_tokens,
            self.forced_max_new_tokens, self.startup_s, self.execute_s, self.question_s,
        ) <= 0:
            raise ValueError("Question limits must be positive")


@dataclass
class Answer:
    letter: str | None
    answer_matches: list[str]
    terminal: str
    turns: int
    error: str | None = None
    transport_error: bool = False


def _write_trace(directory, trace):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "trace.json").write_text(
        json.dumps(trace, ensure_ascii=False) + "\n", encoding="utf-8"
    )


class Agent:
    def __init__(
        self, root: Root, *, memory: MemoryStore, submodel: Submodel,
        settings: Settings = Settings(), frame_cache: Path | None = None,
    ):
        self.root, self.memory, self.submodel = root, memory, submodel
        self.settings = settings
        self.frame_cache = Path(frame_cache).resolve() if frame_cache is not None else None
        self._codec = Codec(root.tokenizer)

    async def answer(self, question: Question, *, trace_dir: Path | None = None) -> Answer:
        settings = self.settings
        deadline = time.monotonic() + settings.question_s
        ledger = TokenLedger(self._codec)
        trace = {"messages": [], "turn_records": []} if trace_dir is not None else None
        turns = 0
        result = None
        stage = "repl_start"

        def add_message(message):
            ledger.message(message)
            if trace is not None:
                trace["messages"].append(message)

        async def call(turn, maximum, reserved, *, forced=False):
            nonlocal stage
            stage = "root"
            ledger.require(
                len(ledger.prefix) + len(ledger.ending) + reserved + 1,
                settings.total_tokens, turn, "generation_prefix",
            )
            ledger.begin_generation()
            maximum = ledger.remaining(maximum, settings.total_tokens, reserved, turn)
            row = None
            if trace is not None:
                row = {
                    "turn": turn, "forced": forced, "input_ids": list(ledger.ids),
                    "max_new_tokens": maximum,
                }
                trace["turn_records"].append(row)
            raw_ids = await self.root.generate(list(ledger.ids), maximum, deadline)
            raw, text, code, dropped, ids, suffix = ledger.reply(raw_ids, forced=forced)
            if row is not None:
                row.update(
                    raw_ids=raw_ids, kept_ids=ids, ending_ids=suffix,
                    raw_response=raw, response=text, code=code, discarded_blocks=dropped,
                )
            ledger.require(len(ids) + len(suffix), settings.total_tokens, turn, "response")
            ledger.ids.extend(ids)
            ledger.ids.extend(suffix)
            if trace is not None:
                trace["messages"].append({"role": "assistant", "content": text})
            return text, code, dropped, row

        try:
            forced = prompts.forced_message(settings.max_turns, question.options)
            reserve = ledger.reserve(forced, settings.forced_max_new_tokens)
            async with asyncio.timeout_at(deadline):
                async with open_session(
                    question, memory=self.memory, submodel=self.submodel, settings=settings,
                    frame_cache=self.frame_cache, deadline=deadline,
                ) as session:
                    for message in session.initial_messages:
                        add_message(message)
                    ledger.require(
                        reserve + len(ledger.prefix) + len(ledger.ending) + 1,
                        settings.total_tokens, 0, "initial_prompt",
                    )
                    for turn in range(1, settings.max_turns + 1):
                        prompt = prompts.turn_message(turn, settings.max_turns)
                        ledger.require(
                            len(ledger.message_ids(prompt)) + reserve
                            + len(ledger.prefix) + len(ledger.ending) + 1,
                            settings.total_tokens, turn, "turn_prompt",
                        )
                        add_message(prompt)
                        _, code, dropped, row = await call(
                            turn, settings.turn_max_new_tokens, reserve
                        )
                        turns += 1
                        if code is None:
                            continue
                        stage = "execute"
                        execute_deadline = min(deadline, time.monotonic() + settings.execute_s)
                        async with asyncio.timeout_at(execute_deadline):
                            executed = await session.execute(code, deadline=execute_deadline)
                        stage = "observation"
                        observed, truncated = prompts.observation(
                            executed.formatted_output, dropped, settings.obs_chars
                        )
                        candidate = executed.final_answer
                        if candidate == "":
                            candidate = None
                        if row is not None:
                            row.update(
                                raw_output=executed.formatted_output, exception=executed.exception,
                                observation=observed, output_truncated=truncated,
                                observation_admitted=False, final_answer=executed.final_answer,
                            )
                        ledger.require(
                            len(ledger.message_ids(observed)) + (0 if candidate else reserve),
                            settings.total_tokens, turn, "observation",
                        )
                        add_message(observed)
                        if row is not None:
                            row["observation_admitted"] = True
                        if candidate is not None:
                            matches = [
                                letter for letter in letters(question.options)
                                if is_correct(str(candidate), letter, question.options)
                            ]
                            letter = extract_letter(str(candidate), question.options)
                            if letter is None and len(matches) == 1:
                                letter = matches[0]
                            result = Answer(letter, matches, "submitted", turns)
                            break
                    else:
                        ledger.require(reserve, settings.total_tokens, turns, "forced_prompt")
                        add_message(forced)
                        text, _, _, _ = await call(
                            turns + 1, settings.forced_max_new_tokens, 0, forced=True
                        )
                        letter = prompts.forced_letter(text, question.options)
                        result = Answer(
                            letter, [letter] if letter else [], "forced" if letter else "no_answer",
                            turns,
                        )
                    stage = "cleanup"
        except asyncio.CancelledError:
            if trace is not None:
                trace["terminal"] = "cancelled"
                try:
                    await asyncio.to_thread(_write_trace, trace_dir, trace)
                except OSError:
                    pass
            raise
        except BudgetExceeded as exc:
            result = Answer(None, [], "over_budget", turns)
            if trace is not None:
                trace["budget_stop"] = exc.detail
        except Exception as exc:
            error_type = getattr(exc, "remote_type", type(exc).__name__)
            error = f"{stage}: {error_type}"
            if result is None:
                result = Answer(None, [], "error", turns, error, error_type in _TRANSPORT_ERRORS)
            elif trace is not None:
                trace["cleanup_error"] = error

        if trace is not None:
            trace.update(asdict(result))
            await asyncio.to_thread(_write_trace, trace_dir, trace)
        return result
