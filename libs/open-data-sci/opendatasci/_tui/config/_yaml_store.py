"""Shared read/write helpers for the flat YAML dicts persisted under ``~/.opendatasci``."""

import os
from pathlib import Path
from typing import Any

import yaml


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    """Return the YAML mapping at *path*, or ``{}`` if absent/invalid."""
    try:
        data = yaml.safe_load(path.read_text())
    except (OSError, yaml.YAMLError):
        return {}
    return data if isinstance(data, dict) else {}


def _save_yaml_dict(path: Path, data: dict[str, Any], *, private: bool = False) -> None:
    """Write *data* to *path*, creating parent directories as needed.

    *private* restricts the file to its owner (0600), for files holding
    credentials.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    text = yaml.safe_dump(data, sort_keys=True)
    if not private:
        path.write_text(text)
        return
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        os.fchmod(f.fileno(), 0o600)  # also tightens a file created before this change
        f.write(text)
