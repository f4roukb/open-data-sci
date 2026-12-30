"""Utilities for the text given to the model."""


def clip_output(text: str, max_chars: int) -> str:
    """*text*, without its middle when it is longer than *max_chars*."""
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
