"""Unit tests for opendatasci._utils.text_utils."""

from opendatasci._utils.text_utils import clip_output

MAX_CHARS = 1_000


def test_a_short_text_is_unchanged() -> None:
    assert clip_output("hello", MAX_CHARS) == "hello"
    assert clip_output("x" * MAX_CHARS, MAX_CHARS) == "x" * MAX_CHARS


def test_a_long_text_keeps_its_start_and_end_and_says_what_is_missing() -> None:
    text = "START" + "x" * 5 * MAX_CHARS + "END"
    clipped = clip_output(text, MAX_CHARS)
    assert clipped.startswith("STARTx")
    assert clipped.endswith("xEND")
    assert f"{len(text) - MAX_CHARS:,} characters left out" in clipped
    assert len(clipped) < MAX_CHARS + 300
