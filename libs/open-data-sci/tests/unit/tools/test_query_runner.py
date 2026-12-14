"""Unit tests for opendatasci.tools._query_runner."""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pandas as pd
import pytest

from opendatasci.tools import _query_runner


class _NoSuchModuleError(Exception):
    pass


@pytest.fixture
def engine(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand in for SQLAlchemy, which only the agent's environment has."""
    engine = MagicMock()
    sqlalchemy = types.ModuleType("sqlalchemy")
    sqlalchemy.create_engine = MagicMock(return_value=engine)  # type: ignore[attr-defined]
    sqlalchemy.text = lambda sql: sql  # type: ignore[attr-defined]
    exc = types.ModuleType("sqlalchemy.exc")
    exc.NoSuchModuleError = _NoSuchModuleError  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "sqlalchemy", sqlalchemy)
    monkeypatch.setitem(sys.modules, "sqlalchemy.exc", exc)
    monkeypatch.setenv("OPENDATASCI_DATABASE_URL", "postgresql://db/sales")
    return engine


def test_missing_sqlalchemy_says_what_to_install(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(sys.modules, "sqlalchemy", None)
    assert _query_runner.main("out.parquet", "SELECT 1") == 1
    out = capsys.readouterr().out
    assert "'sqlalchemy'" in out and "install_from_pypi" in out


def test_saves_the_result_and_prints_a_preview(
    engine: MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    frame = pd.DataFrame({"id": [1, 2]})
    monkeypatch.setattr(pd, "read_sql_query", MagicMock(return_value=frame))
    saved: list[str] = []
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda self, path, index: saved.append(path))
    output = str(tmp_path / "data" / "out.parquet")

    assert _query_runner.main(output, "SELECT id FROM orders") == 0
    assert saved == [output]
    assert (tmp_path / "data").is_dir()
    assert "2 rows, 1 columns" in capsys.readouterr().out
    engine.dispose.assert_called_once()


def test_a_failed_query_prints_the_database_message(
    engine: MagicMock, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(pd, "read_sql_query", MagicMock(side_effect=ValueError("no table")))
    assert _query_runner.main("out.parquet", "SELECT 1") == 1
    assert "ValueError: no table" in capsys.readouterr().out
    engine.dispose.assert_called_once()
