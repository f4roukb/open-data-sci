"""Unit tests for opendatasci.tools._query_runner."""

import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from opendatasci.tools import _query_runner

_URL = "postgres://u:it's@h/db"


@pytest.fixture
def connection(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    """Stand in for DuckDB, which only the agent's environment has."""
    duckdb = types.ModuleType("duckdb")
    duckdb.connect = MagicMock()  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "duckdb", duckdb)
    monkeypatch.setenv("OPENDATASCI_DATABASE_URL", _URL)
    connection: MagicMock = duckdb.connect.return_value.__enter__.return_value
    result = connection.read_parquet.return_value
    result.columns, result.types = ["id"], ["INTEGER"]
    result.__len__.return_value = 2
    return connection


def _statements(connection: MagicMock) -> list[str]:
    return [call.args[0] for call in connection.execute.call_args_list]


@pytest.mark.parametrize("kind", ["postgres", "mysql"])
def test_the_connection_is_read_only(connection: MagicMock, tmp_path: Path, kind: str) -> None:
    assert _query_runner.main(kind, str(tmp_path / "o.parquet"), "SELECT 1") == 0
    [attach] = [s for s in _statements(connection) if s.startswith("ATTACH")]
    assert attach == f"ATTACH 'postgres://u:it''s@h/db' AS source (TYPE {kind}, READ_ONLY)"


def test_community_extensions_are_off(connection: MagicMock, tmp_path: Path) -> None:
    _query_runner.main("postgres", str(tmp_path / "o.parquet"), "SELECT 1")
    connect = sys.modules["duckdb"].connect
    connect.assert_called_once_with(config={"allow_community_extensions": "false"})


def test_the_sql_is_only_a_string_to_duckdb(connection: MagicMock, tmp_path: Path) -> None:
    output = str(tmp_path / "data" / "o.parquet")
    sql = "SELECT 'a') TO '/etc/x' -- why;\n"
    assert _query_runner.main("postgres", output, sql) == 0
    assert _statements(connection)[-1] == (
        "COPY (SELECT * FROM postgres_query('source', "
        "'SELECT ''a'') TO ''/etc/x'' -- why\n/**/')) "
        f"TO '{output}' (FORMAT parquet)"
    )
    assert (tmp_path / "data").is_dir()


def test_prints_a_preview(
    connection: MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert _query_runner.main("postgres", str(tmp_path / "o.parquet"), "SELECT id FROM t") == 0
    out = capsys.readouterr().out
    assert "2 rows, 1 columns" in out
    assert "id: INTEGER" in out


def test_a_failed_query_prints_the_database_message(
    connection: MagicMock, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    connection.execute.side_effect = ValueError("no table")
    assert _query_runner.main("postgres", str(tmp_path / "o.parquet"), "SELECT 1") == 1
    assert "ValueError: no table" in capsys.readouterr().out
