"""Dataset knowledge as Open Knowledge Format (OKF) concepts.

OKF (https://github.com/open-knowledge-format/open-knowledge-format, v0.3)
stores knowledge as a bundle of Markdown files with YAML frontmatter, one
concept per file. The context stores write each dataset's profile card and
notes as concepts, so people and other OKF tools can read, review and correct
them. Fields specific to OpenDataSci use the ``x-opendatasci-`` prefix.

These helpers are storage-agnostic: they build and interpret frontmatter, and
leave where the files live to each store.
"""

import datetime as dt
from typing import Any

from opendatasci._utils.frontmatter import join_frontmatter
from opendatasci._utils.version import package_version

OKF_VERSION = "0.3"
INDEX_FILE = "index.md"
"""Bundle-root file listing every concept (see :func:`render_index`)."""
LOG_FILE = "log.md"
"""Bundle-root change log; like the index, not a concept."""
PROFILE_TYPE = "Dataset Profile"
NOTES_TYPE = "Dataset Notes"
CONTENT_HASH_KEY = "x-opendatasci-content-hash"


def generator() -> str:
    """Return this library's OKF actor id, ``opendatasci/<version>``."""
    return f"opendatasci/{package_version()}"


def concept(
    existing: dict[str, Any],
    *,
    type: str,
    title: str,
    resource: str,
    content_hash: str,
    now: dt.datetime,
) -> dict[str, Any]:
    """Return frontmatter for a concept this library (re)generates at *now*.

    Fields of *existing* frontmatter that people or other tools added — tags,
    ``verified``, ``stale_after``, ... — are kept. Refreshing ``generated``
    makes earlier verifications no longer current, as OKF specifies.
    """
    meta: dict[str, Any] = {"type": type}
    meta.update(existing)
    meta.update(
        type=type,
        title=title,
        resource=resource,
        generated={"by": generator(), "at": now.isoformat()},
    )
    meta[CONTENT_HASH_KEY] = content_hash
    return meta


def notices(meta: dict[str, Any], now: dt.datetime) -> list[str]:
    """Return what a reader should know before trusting a concept.

    Reports a ``deprecated`` status, a ``stale_after`` that has passed, and
    current reviews by people (``human:`` actors verifying at or after
    ``generated.at``).
    """
    found: list[str] = []
    if meta.get("status") == "deprecated":
        successor = meta.get("superseded_by")
        found.append(f"deprecated, superseded by {successor}" if successor else "deprecated")
    stale_after = _as_datetime(meta.get("stale_after"))
    if stale_after is not None and now >= stale_after:
        found.append(f"stale since {stale_after.isoformat()}")
    reviewers = _current_reviewers(meta)
    if reviewers:
        found.append("human-reviewed by " + ", ".join(reviewers))
    return found


def render_index(concepts: list[tuple[str, dict[str, Any]]]) -> str:
    """Return a bundle-root ``index.md`` listing *concepts* (``(path, frontmatter)``)."""
    meta = {
        "okf_version": OKF_VERSION,
        "title": "OpenDataSci dataset knowledge",
        "description": "Dataset profiles and notes recorded by OpenDataSci agents.",
    }
    lines = []
    for path, concept_meta in sorted(concepts):
        title = concept_meta.get("title") or path.removesuffix(".md")
        lines.append(f"- [{title}]({path}) — {concept_meta.get('type')}")
    return join_frontmatter(meta, "# Datasets\n\n" + "".join(f"{line}\n" for line in lines))


def _current_reviewers(meta: dict[str, Any]) -> list[str]:
    verified = meta.get("verified")
    if not isinstance(verified, list):
        return []
    generated = meta.get("generated")
    generated_at = _as_datetime(generated.get("at")) if isinstance(generated, dict) else None
    reviewers = []
    for event in verified:
        if not isinstance(event, dict) or not str(event.get("by", "")).startswith("human:"):
            continue
        at = _as_datetime(event.get("at"))
        if generated_at is None or (at is not None and at >= generated_at):
            reviewers.append(str(event["by"]))
    return reviewers


def _as_datetime(value: Any) -> dt.datetime | None:
    """Read an OKF timestamp: an ISO string or a YAML date/datetime (UTC if naive)."""
    if isinstance(value, str):
        try:
            value = dt.datetime.fromisoformat(value)
        except ValueError:
            return None
    elif isinstance(value, dt.date) and not isinstance(value, dt.datetime):
        value = dt.datetime(value.year, value.month, value.day)
    if not isinstance(value, dt.datetime):
        return None
    return value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
