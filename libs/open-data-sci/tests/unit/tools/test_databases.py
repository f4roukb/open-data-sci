"""Unit tests for opendatasci.tools.databases."""

import sys
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import pytest

from opendatasci.python_env.base import BasePythonEnv
from opendatasci.tools import databases
from opendatasci.tools.databases import QueryDatabaseTool, create_database_tools

_URL = "postgresql+psycopg://analyst:s3cret@db.internal:5432/sales"


def _tool(tmp_path: Path, **connections: str) -> QueryDatabaseTool:
    python_env = MagicMock(spec=BasePythonEnv)
    python_env.python_executable = Path("/env/bin/python")
    tools = create_database_tools(
        connections or {"sales": _URL}, workspace_dir=tmp_path, python_env=python_env, timeout=5
    )
    assert len(tools) == 1
    tool = tools[0]
    assert isinstance(tool, QueryDatabaseTool)
    return tool


async def _query(tool: QueryDatabaseTool, **args: Any) -> str:
    call = {"connection": "sales", "sql": "SELECT 1", "output": "data/sales.parquet"}
    call.update(args)
    return await tool._arun(**call, summary="s", communication="c")


@pytest.fixture
def runs(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Record each run of the query runner instead of starting it."""
    calls: list[dict[str, Any]] = []

    async def fake_run(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str]:
        calls.append({"argv": argv, "env": env, "timeout": timeout})
        return 0, "12 rows"

    monkeypatch.setattr(databases, "_run_query", fake_run)
    return calls


class TestCreateDatabaseTools:
    def test_no_connections_no_tool(self, tmp_path: Path) -> None:
        assert (
            create_database_tools(
                {}, workspace_dir=tmp_path, python_env=MagicMock(spec=BasePythonEnv), timeout=5
            )
            == []
        )

    def test_no_tool_when_no_connection_is_supported(self, tmp_path: Path) -> None:
        assert (
            create_database_tools(
                {"events": "snowflake://u:p@account/db"},
                workspace_dir=tmp_path,
                python_env=MagicMock(spec=BasePythonEnv),
                timeout=5,
            )
            == []
        )

    def test_description_names_connections_and_databases_never_urls(self, tmp_path: Path) -> None:
        tool = _tool(tmp_path, sales=_URL, events="mysql://u:p@h/events")
        assert "sales (postgresql)" in tool.description
        assert "events (mysql)" in tool.description
        assert "s3cret" not in tool.description
        assert "db.internal" not in tool.description


class TestQuery:
    async def test_runs_the_runner_with_the_environment_python(
        self, tmp_path: Path, runs: list[dict[str, Any]]
    ) -> None:
        result = await _query(_tool(tmp_path), sql="SELECT * FROM orders")
        assert result == "Saved to data/sales.parquet: 12 rows"
        [run] = runs
        assert run["argv"][:2] == ["/env/bin/python", "-I"]
        assert run["argv"][2] == str(Path(databases.__file__).parent / "_query_runner.py")
        assert run["argv"][3:] == [
            "postgres",
            str(tmp_path / "data" / "sales.parquet"),
            "SELECT * FROM orders",
        ]
        assert run["timeout"] == 5

    async def test_only_the_url_and_harmless_variables_reach_the_runner(
        self, tmp_path: Path, runs: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-x")
        monkeypatch.setenv("HOME", "/home/me")
        await _query(_tool(tmp_path))
        env = runs[0]["env"]
        assert env["OPENDATASCI_DATABASE_URL"] == "postgres://analyst:s3cret@db.internal:5432/sales"
        assert env["HOME"] == "/home/me"
        assert "ANTHROPIC_API_KEY" not in env

    @pytest.mark.parametrize(
        ("url", "kind", "used"),
        [
            ("postgresql://u:p@h/d", "postgres", "postgres://u:p@h/d"),
            ("postgresql+psycopg://u:p@h/d", "postgres", "postgres://u:p@h/d"),
            ("mysql+pymysql://u:p@h/d", "mysql", "mysql://u:p@h/d"),
            ("mariadb://u:p@h/d", "mysql", "mysql://u:p@h/d"),
        ],
    )
    async def test_the_url_is_given_as_duckdb_reads_it(
        self, tmp_path: Path, runs: list[dict[str, Any]], url: str, kind: str, used: str
    ) -> None:
        await _query(_tool(tmp_path, sales=url))
        assert runs[0]["argv"][3] == kind
        assert runs[0]["env"]["OPENDATASCI_DATABASE_URL"] == used

    async def test_other_databases_are_not_supported(
        self, tmp_path: Path, runs: list[dict[str, Any]]
    ) -> None:
        tool = _tool(tmp_path, sales=_URL, events="snowflake://u:s3cret@account/db")
        assert "events" not in tool.description
        assert "events" not in await _query(tool, connection="crm")
        result = await _query(tool, connection="events")
        assert "isn't supported" in result and "s3cret" not in result
        assert runs == []

    async def test_unknown_connection_lists_the_configured_ones(
        self, tmp_path: Path, runs: list[dict[str, Any]]
    ) -> None:
        result = await _query(_tool(tmp_path), connection="crm")
        assert "crm" in result and "sales" in result
        assert runs == []

    @pytest.mark.parametrize(
        "output", ["../out.parquet", "/tmp/out.parquet", ".opendatasci/x.parquet", "out.csv"]
    )
    async def test_output_must_be_a_parquet_file_in_the_workspace(
        self, tmp_path: Path, runs: list[dict[str, Any]], output: str
    ) -> None:
        result = await _query(_tool(tmp_path), output=output)
        assert "output" in result.lower()
        assert runs == []

    async def test_output_symlinked_out_of_the_workspace_is_refused(
        self, tmp_path: Path, runs: list[dict[str, Any]]
    ) -> None:
        workspace, outside = tmp_path / "ws", tmp_path / "outside"
        workspace.mkdir()
        outside.mkdir()
        (workspace / "link").symlink_to(outside)
        result = await _query(_tool(workspace), output="link/out.parquet")
        assert "output" in result.lower()
        assert runs == []

    @pytest.mark.parametrize("url", ["sqlite:///data.db", "duckdb:///data.duckdb"])
    async def test_file_databases_are_left_to_execute(
        self, tmp_path: Path, runs: list[dict[str, Any]], url: str
    ) -> None:
        result = await _query(_tool(tmp_path, sales=url))
        assert "execute" in result
        assert runs == []

    async def test_a_failed_query_is_reported(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def failing(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str]:
            return 1, "relation orders does not exist"

        monkeypatch.setattr(databases, "_run_query", failing)
        result = await _query(_tool(tmp_path))
        assert result.startswith("Query failed")
        assert "relation orders does not exist" in result

    async def test_errors_never_show_the_url_or_password(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        async def leaky(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str]:
            return 1, f"can't connect to {env['OPENDATASCI_DATABASE_URL']}; s3cr%40t or s3cr@t"

        monkeypatch.setattr(databases, "_run_query", leaky)
        url = "postgresql://analyst:s3cr%40t@db.internal:5432/sales"
        result = await _query(_tool(tmp_path, sales=url))
        assert "s3cr" not in result
        assert "db.internal" not in result


class TestRunQuery:
    async def test_returns_exit_code_and_output(self) -> None:
        code, output = await databases._run_query(
            [sys.executable, "-c", "print('hi'); raise SystemExit(3)"], {}, timeout=10
        )
        assert (code, output.strip()) == (3, "hi")

    async def test_times_out_and_stops_the_query(self) -> None:
        code, output = await databases._run_query(
            [sys.executable, "-c", "import time; time.sleep(30)"], {}, timeout=0.5
        )
        assert code != 0
        assert "timed out" in output


class TestOnlyReads:
    """Nothing may change the database: the runner never commits, but SQL can
    commit by itself, and some databases commit every statement."""

    @pytest.mark.parametrize(
        ("sql", "named"),
        [
            ("delete from orders", "DELETE"),
            ("DROP TABLE orders", "DROP"),
            ("/* select */ update orders set amount = 0", "UPDATE"),
            ("with x as (delete from orders returning id) select * from x", "DELETE"),
            ("select * into copy_of_orders from orders", "INTO"),
            ("explain (analyze, buffers) delete from orders", "EXPLAIN"),
            ("SHOW search_path", "SHOW"),
            ("truncate orders", "TRUNCATE"),
            ("copy (select 1) to program 'true'", "COPY"),
            ("call purge()", "CALL"),
            ("vacuum", "VACUUM"),
            ("commit", "COMMIT"),
            ("set role admin", "SET"),
        ],
    )
    async def test_the_agent_is_told_what_is_not_allowed(
        self, tmp_path: Path, runs: list[dict[str, Any]], sql: str, named: str
    ) -> None:
        result = await _query(_tool(tmp_path), sql=sql)
        assert "only reads" in result
        assert f"allow {named}" in result
        assert runs == []

    @pytest.mark.parametrize("sql", ["delete from orders; commit; select 1", "", ";", "-- x"])
    async def test_a_script_is_refused(
        self, tmp_path: Path, runs: list[dict[str, Any]], sql: str
    ) -> None:
        assert "exactly one query" in await _query(_tool(tmp_path), sql=sql)
        assert runs == []

    async def test_what_cannot_be_checked_does_not_run(
        self, tmp_path: Path, runs: list[dict[str, Any]]
    ) -> None:
        assert "didn't run" in await _query(_tool(tmp_path), sql="select from where (")
        assert runs == []

    @pytest.mark.parametrize(
        "sql",
        [
            "select 1;\n",
            "-- the orders\nselect * from orders where note = 'a; delete from b'",
            "WITH o AS (SELECT 1) SELECT * FROM o",
            "(select 1) union (select 2)",
            "select '{\"a\": 1}'::jsonb ->> 'a'",
            "values (1), (2)",
        ],
    )
    async def test_queries_run(self, tmp_path: Path, runs: list[dict[str, Any]], sql: str) -> None:
        assert (await _query(_tool(tmp_path), sql=sql)).startswith("Saved")
        assert len(runs) == 1

    async def test_the_sql_is_read_as_its_database_does(
        self, tmp_path: Path, runs: list[dict[str, Any]]
    ) -> None:
        tool = _tool(tmp_path, sales="mysql+pymysql://u:p@h/db")
        assert (await _query(tool, sql="select `a` from `orders`")).startswith("Saved")
        assert (await _query(tool, sql="show tables")).startswith("Saved")

    @pytest.mark.parametrize(
        "sql",
        [
            "select 1 into outfile '/tmp/x'",
            "select 1 /*! into outfile '/tmp/x' */",
            "select 1 /*M! into outfile '/tmp/x' */",
        ],
    )
    async def test_mysql_may_not_write_a_file_on_its_server(
        self, tmp_path: Path, runs: list[dict[str, Any]], sql: str
    ) -> None:
        await _query(_tool(tmp_path, sales="mysql://u:p@h/db"), sql=sql)
        assert runs == []


class TestDatabaseFiles:
    async def test_the_agent_is_told_where_the_file_is(self, tmp_path: Path) -> None:
        tool = _tool(tmp_path, shop="sqlite:////data/shop.db")
        assert "/data/shop.db" in tool.description
        assert "/data/shop.db" in await _query(tool, connection="shop")

    async def test_a_token_in_the_url_is_not_shown(self, tmp_path: Path) -> None:
        tool = _tool(tmp_path, lake="duckdb:///md:lake?motherduck_token=s3cret")
        assert "s3cret" not in tool.description
        assert "s3cret" not in await _query(tool, connection="lake")
