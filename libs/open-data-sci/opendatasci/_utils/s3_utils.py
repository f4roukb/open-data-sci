"""Helpers shared by the S3-backed stores (requires the ``aws`` extra)."""

import posixpath

from botocore.exceptions import ClientError


def error_code(error: ClientError) -> str:
    """Return the S3 error code of *error* (e.g. ``"NoSuchKey"``)."""
    return str(error.response.get("Error", {}).get("Code", ""))


def is_missing_key(error: ClientError) -> bool:
    """Whether *error* means the requested object does not exist."""
    return error_code(error) in ("404", "NoSuchKey")


def normalize_key(path: str) -> str | None:
    """Return *path* normalised, relative to a root prefix; ``None`` if it escapes the root."""
    norm = posixpath.normpath(path)
    if norm.startswith("/") or norm == ".." or norm.startswith("../"):
        return None
    return norm
