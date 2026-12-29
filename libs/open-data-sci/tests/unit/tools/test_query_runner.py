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


def test_the_sql_reaches_the_driver_as_written(
    engine: MagicMock, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Colons and percent signs in it are not parameters."""
    read = MagicMock(return_value=pd.DataFrame({"a": [1]}))
    monkeypatch.setattr(pd, "read_sql_query", read)
    monkeypatch.setattr(pd.DataFrame, "to_parquet", lambda *args, **kwargs: None)
    sql = "SELECT '{\"a\":1}'::jsonb WHERE x LIKE '%:b'"
    assert _query_runner.main(str(tmp_path / "o.parquet"), sql) == 0
    connection = engine.connect.return_value.__enter__.return_value
    connection.execution_options.assert_called_once_with(no_parameters=True)
    read.assert_called_once_with(sql, connection.execution_options.return_value)


def test_a_result_parquet_cannot_hold_is_reported_without_a_traceback(
    engine: MagicMock,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    frame = pd.DataFrame([[1, 2]], columns=["a", "a"])
    monkeypatch.setattr(pd, "read_sql_query", MagicMock(return_value=frame))
    monkeypatch.setattr(
        pd.DataFrame, "to_parquet", MagicMock(side_effect=ValueError("Duplicate column names"))
    )
    assert _query_runner.main(str(tmp_path / "o.parquet"), "SELECT 1 a, 2 a") == 1
    assert "ValueError: Duplicate column names" in capsys.readouterr().out
