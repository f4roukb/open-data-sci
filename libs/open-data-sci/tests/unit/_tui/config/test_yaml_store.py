"""Unit tests for the flat YAML read/write helpers."""

import stat

from opendatasci._tui.config._yaml_store import _load_yaml_dict, _save_yaml_dict


def _mode(path) -> int:
    return stat.S_IMODE(path.stat().st_mode)


def test_round_trips_a_dict(tmp_path) -> None:
    path = tmp_path / "sub" / "a.yaml"
    _save_yaml_dict(path, {"b": 1, "a": "x"})
    assert _load_yaml_dict(path) == {"a": "x", "b": 1}


def test_missing_or_non_dict_file_loads_empty(tmp_path) -> None:
    assert _load_yaml_dict(tmp_path / "missing.yaml") == {}
    path = tmp_path / "list.yaml"
    path.write_text("- 1\n- 2\n")
    assert _load_yaml_dict(path) == {}


def test_private_file_is_owner_only(tmp_path) -> None:
    path = tmp_path / "secret.yaml"
    _save_yaml_dict(path, {"k": "v"}, private=True)
    assert _mode(path) == 0o600
    assert _load_yaml_dict(path) == {"k": "v"}


def test_private_tightens_an_existing_file(tmp_path) -> None:
    path = tmp_path / "secret.yaml"
    path.write_text("k: old\n")
    path.chmod(0o644)
    _save_yaml_dict(path, {"k": "new"}, private=True)
    assert _mode(path) == 0o600
    assert _load_yaml_dict(path) == {"k": "new"}
