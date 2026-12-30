"""Unit tests for the persisted user-settings store."""

import pytest

from opendatasci._tui.config import settings
from opendatasci._utils.fs_utils import opendatasci_home_dir


@pytest.fixture
def settings_path(tmp_path, monkeypatch):
    path = tmp_path / "settings" / "global.yaml"
    monkeypatch.setattr(settings, "SETTINGS_PATH", path)
    return path


def test_settings_live_under_the_opendatasci_home() -> None:
    assert settings.SETTINGS_PATH == opendatasci_home_dir() / "settings" / "global.yaml"


def test_missing_file_loads_as_empty(settings_path) -> None:
    assert settings.load_settings() == {}


def test_save_values_merges_with_existing_entries(settings_path) -> None:
    settings.save_settings_values({"theme": "dark"})
    settings.save_settings_values({"name": "Bot"})
    assert settings.load_settings() == {"name": "Bot", "theme": "dark"}
