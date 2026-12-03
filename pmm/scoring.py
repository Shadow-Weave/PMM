"""WorldMM eval/eval.py scoring semantics, including the leading-letter quirk."""

import re
from collections.abc import Mapping

ALPHABET = "ABCDEFGH"


def letters(options):
    """Contiguous source option letters, including DramaVQA's seven/eight choices."""
    if not isinstance(options, Mapping) or not 2 <= len(options) <= len(ALPHABET) or set(options) != set(ALPHABET[:len(options)]):
        raise ValueError("Options must use two through eight contiguous letters A-H")
    return ALPHABET[:len(options)]


def extract_letter(text: str, options=None) -> str | None:
    alphabet = letters(options) if options is not None else ALPHABET
    match = re.match(r"\(?([" + alphabet + alphabet.lower() + r"])(?=[.):,\s]|$)", text.strip())
    return match.group(1).upper() if match else None


def is_correct(response: str, gold: str, options: dict[str, str], strict: bool = True) -> bool:
    def normalize(text: str) -> str:
        return text.lower().strip().rstrip(".,)")

    def extract_choice_letter(text: str) -> str | None:
        match = re.match(r"\(?([A-Za-z])[\.\)]?\s*", text.strip())
        return match.group(1).upper() if match else None

    pred_norm = normalize(response)
    gold_candidate = normalize(options[gold])
    if pred_norm == gold_candidate:
        return True
    pred_letter = extract_letter(response, options) if strict else extract_choice_letter(response)
    if pred_letter == gold:
        return True
    full_patterns = [normalize(f"{gold}. {options[gold]}"), normalize(f"({gold}) {options[gold]}")]
    if pred_norm in full_patterns:
        return True
    return False


def is_single_letter(response: str, options=None) -> bool:
    value = response.strip("(). \t\r\n").upper()
    return len(value) == 1 and value in (letters(options) if options is not None else ALPHABET)
