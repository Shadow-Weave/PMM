import pytest

from pmm.scoring import extract_letter, is_correct, letters


@pytest.mark.parametrize(
    "response,gold,expected",
    [
        ("  (b)  ", "B", True),
        ("circle.", "A", True),
        ("B. Circle", "B", True),
        ("Circle and square", "C", False),
        ("bicycle", "B", False),
        ("A", "B", False),
        ("C: triangle", "C", True),
    ],
)
def test_worldmm_scoring(response, gold, expected):
    assert is_correct(response, gold, {"A": "Circle", "B": "Square", "C": "Triangle"}) is expected


def test_leading_letter_only_when_delimited():
    assert extract_letter(" a,b") == "A"
    assert extract_letter("abc") is None
    assert extract_letter("H", {"A": "One", "B": "Two"}) is None
    assert letters(dict.fromkeys("HGFEDCBA")) == "ABCDEFGH"
    with pytest.raises(ValueError):
        letters({"A": "One", "C": "Three"})
