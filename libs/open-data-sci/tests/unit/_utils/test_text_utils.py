"""Unit tests for opendatasci._utils.text_utils."""

from opendatasci._utils.text_utils import MAX_OUTPUT_CHARS, clip_output


def test_a_short_text_is_unchanged() -> None:
    assert clip_output("hello") == "hello"
    assert clip_output("x" * MAX_OUTPUT_CHARS) == "x" * MAX_OUTPUT_CHARS


def test_a_long_text_keeps_its_start_and_end_and_says_what_is_missing() -> None:
    text = "START" + "x" * 5 * MAX_OUTPUT_CHARS + "END"
    clipped = clip_output(text)
    assert clipped.startswith("STARTx")
    assert clipped.endswith("xEND")
    assert f"{len(text) - MAX_OUTPUT_CHARS:,} characters left out" in clipped
    assert len(clipped) < MAX_OUTPUT_CHARS + 300
