"""Unit tests for the persisted provider-credentials store."""

import stat

import pytest

from opendatasci._tui.config import secrets
from opendatasci._utils.fs_utils import opendatasci_home_dir


@pytest.fixture
def secrets_path(tmp_path, monkeypatch):
    path = tmp_path / "secrets" / "api.yaml"
    monkeypatch.setattr(secrets, "SECRETS_PATH", path)
    return path


def test_secrets_live_under_the_opendatasci_home() -> None:
    assert secrets.SECRETS_PATH == opendatasci_home_dir() / "secrets" / "api.yaml"


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_secret_file_is_owner_only(secrets_path) -> None:
    secrets.save_secret_values({"anthropic_api_key": "sk-1"})
    assert _mode(secrets_path) == 0o600


def test_existing_readable_file_is_tightened(secrets_path) -> None:
    secrets_path.parent.mkdir(parents=True)
    secrets_path.write_text("openai_api_key: old\n")
    secrets_path.chmod(0o644)
    secrets.save_secret_values({"openai_api_key": "sk-2"})
    assert _mode(secrets_path) == 0o600


def test_save_values_merges_with_existing_entries(secrets_path) -> None:
    secrets.save_secret_values({"anthropic_api_key": "sk-1"})
    secrets.save_secret_values({"azure_endpoint": "https://r.openai.azure.com"})
    assert secrets.load_secrets() == {
        "anthropic_api_key": "sk-1",
        "azure_endpoint": "https://r.openai.azure.com",
    }
