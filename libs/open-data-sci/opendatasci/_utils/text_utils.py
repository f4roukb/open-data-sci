"""Utilities for the text given to the model."""

# About 10,000 tokens: plenty to work with, and a small part of any model's context.
MAX_OUTPUT_CHARS = 30_000


def clip_output(text: str, max_chars: int = MAX_OUTPUT_CHARS) -> str:
    """*text*, without its middle when it is longer than *max_chars*.

    One huge output (a file that is a single long line, a command that prints a
    dataset) would overflow the model's context, and stay in the conversation, so
    that every later request would fail too.
    """
    left_out = len(text) - max_chars
    if left_out <= 0:
        return text
    half = max_chars // 2
    return (
        f"{text[:half]}\n\n"
        f"[... {left_out:,} characters left out: too long to show whole. If you need them, "
        "get a smaller part, or save the output to a file and search it. ...]\n\n"
        f"{text[-half:]}"
    )
