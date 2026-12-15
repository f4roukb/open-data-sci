"""Persisted user settings collected through the startup wizard and ``/config``.

Stores plain field->value pairs (theme, tips, provider/model selections,
agent name, worker timeout, ...) so that once a user sets a value
through the wizard or the ``/config`` panel, subsequent launches reuse it
instead of asking or falling back to defaults.
"""

from typing import Any

from opendatasci._tui.config._yaml_store import _load_yaml_dict, _save_yaml_dict
from opendatasci._utils.fs_utils import opendatasci_home_dir

SETTINGS_PATH = opendatasci_home_dir() / "settings" / "global.yaml"


def load_settings() -> dict[str, Any]:
    """Return the persisted settings, or ``{}`` if absent/invalid."""
    return _load_yaml_dict(SETTINGS_PATH)


def save_settings_values(values: dict[str, Any]) -> None:
    """Persist ``field: value`` pairs, preserving any existing entries."""
    data = load_settings()
    data.update(values)
    _save_yaml_dict(SETTINGS_PATH, data)
