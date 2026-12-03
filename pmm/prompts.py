"""The English prompt additions supplied to the unchanged rlm engine."""

import re
from typing import Any
from .scoring import letters


def build(
    question: str,
    options: dict[str, str],
    context: dict[str, Any],
    max_iterations: int,
) -> tuple[str, str]:
    root_prompt = (
        question + "\n" + "\n".join(f"{letter}. {text}" for letter, text in options.items())
    )
    metadata = "\n".join(
        f"{key}: {len(value)} records, {len(str(value))} characters."
        for key, value in context.items()
        if isinstance(value, list)
    )
    video = context["video"]
    structure = f"video has {', '.join(video)}; {', '.join(key for key, value in context.items() if isinstance(value, list))} are lists of records."
    time_metadata = ""
    if "duration_s" in video:
        time_metadata += f"Video duration: {video['duration_s']} seconds.\n"
    if "now" in video:
        time_metadata += f"Current time: {video['now']} ({video['now_s']} seconds since DAY1 midnight). Convert seconds with day = int(t // 86400) + 1; the remainder is the clock time in that day. All text lists retain only records with label end time t1 at or before the current time. Visual reads are also truncated to this time.\n"
    user_prologue = f"""Answer the video multiple-choice question using the context and the available tools.
The context is a dictionary: {structure}
Every text record has t0 and t1 (absolute seconds on the context time axis) and text. Records are sorted by t0. An empty asr means no transcript is available.
{time_metadata}
{metadata}
Use Python to locate evidence; llm_query can read selected text, and see can read selected frames. For a child llm_query input, preferably stay below about 300,000 characters: the model window is 131072 tokens. This is a capacity suggestion; oversized inputs can return an error string.
Submit exactly one option letter A, B, C, or D, with no explanation or other text:
answer["content"] = "<chosen letter>"
answer["ready"] = True
"""
    rules = (
        "Write exactly one repl block per reply, then wait for its real output before writing the next block. Only the first block of a reply is executed.\n"
        f"You have at most {max_iterations} turns. In the last turn you must submit the answer.\n"
    )
    user_prologue = user_prologue.replace(
        "Submit exactly one option letter", rules + "Submit exactly one option letter"
    )
    alphabet = letters(options)
    choices = ", ".join(alphabet[:-1]) + ", or " + alphabet[-1]
    user_prologue = user_prologue.replace("A, B, C, or D", choices)
    demo = {
        "video": {"id": "FICTIONAL_COPPER_KITE_V0", "duration_s": 90.0},
        "caption_10s": [
            {
                "t0": 20.0,
                "t1": 30.0,
                "text": "Invented explorer Zephyra launches a copper kite beside the violet tower.",
            }
        ],
        "caption_30s": [
            {
                "t0": 0.0,
                "t1": 30.0,
                "text": "A fictional copper kite ceremony takes place beside a violet tower on Cloudglass Island.",
            }
        ],
        "caption_3min": [
            {
                "t0": 0.0,
                "t1": 90.0,
                "text": "This invented island journey follows Zephyra from the prism dock to the violet tower.",
            }
        ],
        "caption_10min": [
            {
                "t0": 0.0,
                "t1": 90.0,
                "text": "An imaginary traveler explores Cloudglass Island and launches a copper kite.",
            }
        ],
        "asr": [
            {
                "t0": 22.0,
                "t1": 25.0,
                "text": "My copper kite will fly next to this violet tower, says the imaginary Zephyra.",
            }
        ],
    }
    user_prologue += f"""
Fictional example (all content is invented; illustrative only).
For this demonstration the question is: Where does Zephyra launch the copper kite?
Options: A. Prism dock; B. Amber cave; C. Violet tower; D. Silver bridge.
In a real task use context and the actual question/options, not the invented data below.
```repl
demo_context = {demo!r}
hits = [r for r in demo_context["asr"] + demo_context["caption_10s"] if "copper kite" in r["text"].lower()]
t0, t1 = hits[0]["t0"], hits[0]["t1"]
block = "\\n".join(r["text"] for r in demo_context["caption_30s"] + demo_context["caption_3min"])
evidence = llm_query("Read this text and locate the kite launch: " + block)
verification = see(t0, t1, "Where does Zephyra launch the copper kite? A. Prism dock; B. Amber cave; C. Violet tower; D. Silver bridge.")
# The fictional evidence and verification identify the violet tower.
answer["content"] = "C"
answer["ready"] = True
```
"""
    return root_prompt, user_prologue


LAST_TURN = 'This is the last turn. In this turn\'s repl block, set answer["content"] to one letter and answer["ready"] = True.'
BLOCK = re.compile(r"```repl\s*\n(.*?)\n```", re.DOTALL)


def forced_letter(text, options):
    match = re.search(r"(?<![A-Za-z0-9])[" + letters(options) + r"](?![A-Za-z0-9])", text or "")
    return match.group(0) if match else None


def turn_message(turn, maximum):
    text = f"Turn {turn}/{maximum}:"
    if turn == 1:
        text = (
            "You have not interacted with the REPL environment or seen your prompt / context "
            "yet. Look at the context first; do not provide a final answer yet.\n\n" + text
        )
    if turn == maximum:
        text += "\n" + LAST_TURN
    return {"role": "user", "content": text}


def forced_message(maximum, options):
    alphabet = letters(options)
    choices = ", ".join(alphabet[:-1]) + ", or " + alphabet[-1]
    return {
        "role": "user",
        "content": f"You have used all {maximum} turns. Reply with only one letter: {choices}.",
    }


def first_block(text):
    matches = list(BLOCK.finditer(text))
    if not matches:
        return text, None, 0, None
    first = matches[0]
    return text[: first.end()], first.group(1).strip(), len(matches) - 1, first.end()


def observation(formatted_output, dropped, limit):
    truncated = len(formatted_output) > limit
    if truncated:
        formatted_output = (
            formatted_output[:limit] + f"... + [{len(formatted_output) - limit} chars...]"
        )
    notice = (
        (
            f"Only the first repl block was executed; {dropped} later blocks were discarded. "
            "Write one block per turn.\n"
        )
        if dropped
        else ""
    )
    return {"role": "user", "content": notice + "REPL output:\n" + formatted_output}, truncated
