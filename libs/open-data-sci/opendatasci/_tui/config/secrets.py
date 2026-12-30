"""Persisted provider credentials collected through the onboarding overlay
and the ``/config`` Providers section.

Stores plain field->value pairs (API keys, regions, endpoints, ...) so that
once a user supplies a missing value through the TUI onboarding overlay,
subsequent launches don't ask again. Lowest-precedence source: CLI flags and
environment variables (including ``.env``) always override it.
"""

from typing import Any

from opendatasci._tui.config._yaml_store import _load_yaml_dict, _save_yaml_dict
from opendatasci._utils.fs_utils import opendatasci_home_dir

SECRETS_PATH = opendatasci_home_dir() / "secrets" / "api.yaml"


def load_secrets() -> dict[str, Any]:
    """Return the persisted provider credentials, or ``{}`` if absent/invalid."""
    return _load_yaml_dict(SECRETS_PATH)


def save_secret_values(values: dict[str, Any]) -> None:
    """Persist ``field: value`` pairs, preserving any existing entries."""
    data = load_secrets()
    data.update(values)
    _save_yaml_dict(SECRETS_PATH, data, private=True)
