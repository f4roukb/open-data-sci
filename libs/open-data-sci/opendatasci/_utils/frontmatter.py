"""Markdown files with a YAML frontmatter block (Agent Skills, OKF)."""

from typing import Any

import yaml


def split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    """Split Markdown *text* into ``(frontmatter, body)``.

    Text without a well-formed YAML mapping between leading ``---`` fences is
    returned whole as the body, with empty frontmatter.
    """
    if text.startswith("---\n"):
        header, fence, body = text[4:].partition("\n---\n")
        if fence:
            try:
                meta = yaml.safe_load(header)
            except yaml.YAMLError:
                return {}, text
            return (meta if isinstance(meta, dict) else {}), body
    return {}, text


def join_frontmatter(meta: dict[str, Any], body: str) -> str:
    """Return Markdown with *meta* as its YAML frontmatter, followed by *body*."""
    header = yaml.safe_dump(meta, sort_keys=False, allow_unicode=True)
    return f"---\n{header}---\n{body}"
