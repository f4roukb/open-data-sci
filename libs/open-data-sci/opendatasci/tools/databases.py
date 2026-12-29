"""Tool for querying the user's databases from the desktop.

Sandboxed commands can't reach databases: their network goes only through
proxies that database drivers don't use, and they hold no credentials. So the
query runs outside the sandbox, with the agent's Python environment and only
the connection's URL, and its result is saved to the workspace for the agent
to analyse in the sandbox. The agent never sees the URL.
"""

import asyncio
import os
import re
from pathlib import Path
from typing import Any, ClassVar, override
from urllib.parse import urlsplit

import sqlglot
from langchain_core.tools import BaseTool
from pydantic import BaseModel, model_validator
from sqlglot import Dialect, exp
from sqlglot.errors import SqlglotError

from opendatasci.python_env.base import BasePythonEnv
from opendatasci.tools.base import OpenDataSciBaseTool
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

_RUNNER = Path(__file__).parent / "_query_runner.py"
_URL_VARIABLE = "OPENDATASCI_DATABASE_URL"
# Not secrets: what drivers need to find certificates, caches and the user's
# own credential files (e.g. ~/.pgpass, Google application credentials).
_ENV_PASSTHROUGH = (
    "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP",  # Windows
    "HOME", "PATH", "LANG", "LC_ALL", "TMPDIR",
    "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "GOOGLE_APPLICATION_CREDENTIALS",
)  # fmt: skip
# Their SQL can read and write the machine's files, and their files are in the
# workspace anyway, where execute reaches them in the sandbox.
_FILE_DATABASES = frozenset({"sqlite", "duckdb"})


def _database(url: str) -> str:
    """The database a SQLAlchemy URL is for, e.g. ``postgresql`` for ``postgresql+psycopg://...``."""
    return url.split(":", 1)[0].split("+", 1)[0]


def _database_file(url: str) -> str:
    """The file a SQLite or DuckDB URL is for, without its options, which may hold a token."""
    return url.partition(":///")[2].partition("?")[0]


# sqlglot's name of a database, where it isn't the URL's.
_DIALECTS = {"postgresql": "postgres", "mariadb": "mysql", "mssql": "tsql"}
# What a statement that reads is, and what it may not contain (``WITH x AS (DELETE ...)``).
_READS = (exp.Query, exp.Values, exp.Show, exp.Describe)
_CHANGES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Into,
    exp.Create, exp.Drop, exp.Alter, exp.TruncateTable, exp.Copy,
)  # fmt: skip
_EXPLAIN_OPTIONS = re.compile(r"\s*(\([^)]*\)|(analyze|verbose)\b)", re.IGNORECASE)


def _refusal(sql: str, database: str) -> str | None:
    """Why *sql* may not run on *database*, for the agent; ``None`` for one query that reads.

    The runner never commits, but that isn't enough: a script can hold its own
    ``COMMIT``, and some databases commit schema changes, or every statement, by
    themselves. A query can still call a function that changes something: only a
    read-only user rules that out.
    """
    dialect = _DIALECTS.get(database, database)
    if Dialect.get(dialect) is None:
        dialect = ""  # the generic one
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=dialect) if s is not None]
    except SqlglotError as exc:
        detail = str(exc).splitlines()[0]
        return f"Can't tell whether this query only reads, so it didn't run: {detail}"
    if len(statements) != 1:
        return "Give exactly one query per call, not a script."
    statement = statements[0]
    if isinstance(statement, exp.Command):  # what sqlglot doesn't look into
        name, rest = str(statement.this).upper(), statement.text("expression")
        if name == "SHOW":
            return None
        if name == "EXPLAIN":
            while option := _EXPLAIN_OPTIONS.match(rest):
                rest = rest[option.end() :]
            return _refusal(rest, database)
    else:
        change = statement.find(*_CHANGES)
        if change is None and isinstance(statement, _READS):
            return None
        name = (change or statement).key.upper()
    return (
        f"This tool only reads: it doesn't allow {name}, and nothing ran. If the task needs "
        "the database changed, tell the user, who can do it themselves."
    )


async def _run_query(argv: list[str], env: dict[str, str], timeout: float) -> tuple[int, str]:
    """Run *argv* with exactly *env*; return its exit code and output, or stop it after *timeout*."""
    proc = await asyncio.create_subprocess_exec(
        *argv,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        stdout, _ = await asyncio.wait_for(proc.communicate(), timeout)
    except TimeoutError:
        proc.kill()
        await proc.wait()
        return 1, f"The query timed out after {timeout:g}s and was stopped."
    return proc.returncode or 0, stdout.decode(errors="replace")


class QueryDatabaseTool(OpenDataSciBaseTool):
    """Run SQL on one of the user's configured databases and save the result as Parquet."""

    class CallArgs(BaseModel):
        connection: str
        sql: str
        output: str
        summary: str
        communication: str | None = None

    TOOL_NAME: ClassVar[str] = "query_database"
    name: str = TOOL_NAME
    description: str = ""  # Names the connections: set by _describe.
    args_schema: type[BaseModel] = CallArgs

    connections: dict[str, str]
    workspace_dir: Path
    python_env: BasePythonEnv
    timeout: float

    @model_validator(mode="after")
    def _describe(self) -> "QueryDatabaseTool":
        names = ", ".join(
            f"{name} ({_database(url)} file {_database_file(url)}: open it with execute instead)"
            if _database(url) in _FILE_DATABASES
            else f"{name} ({_database(url)})"
            for name, url in self.connections.items()
        )
        self.description = f"""\
Run a SQL query on one of the user's databases and save the result to a Parquet file in \
the workspace, then analyse that file with execute (DuckDB, polars, pandas). The query runs \
outside the sandbox with the connection's credentials, which you never see.

Connections: {names}.

Write SQL in the connection's dialect, and select only the rows and columns the task needs: \
filter and aggregate large tables in SQL. One query per call, which may only read: \
statements that change the database (INSERT, UPDATE, DELETE, DROP, ...) are refused. It needs sqlalchemy and the database's driver in the environment: when the \
result names a missing package, install it with install_from_pypi (the \
python-environment skill's database reference lists them).

Args:
    connection:    One of the connections above.
    sql:           The query.
    output:        Workspace-relative path of the Parquet file to write (e.g. "data/orders.parquet").
    summary:       3-4 word status label (e.g. "Querying monthly orders").
    communication: Optional update to the user that follows on from your previous ones:
                   what you've found and what you're doing next. The user sees only
                   these updates and your final answer, so keep them informed as you go,
                   but leave it out when there's nothing new to say
                   (e.g. "The schema has an orders table; let me pull last year's orders.")."""
        return self

    def _output_path(self, output: str) -> Path | None:
        """Where *output* resolves in the workspace, or None if it's not allowed."""
        root = self.workspace_dir.resolve()
        relative = Path(output)
        if relative.is_absolute() or relative.suffix != ".parquet":
            return None
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path.is_relative_to(root / OPENDATASCI_DIRNAME):
            return None
        return path

    def _scrub(self, text: str, url: str) -> str:
        """*text* without the connection's URL or password."""
        text = text.replace(url, "<connection URL>")
        password = urlsplit(url).password
        return text.replace(password, "***") if password else text

    @override
    async def _arun(
        self,
        connection: str,
        sql: str,
        output: str,
        summary: str,
        communication: str | None = None,
        **kwargs: Any,
    ) -> str:
        url = self.connections.get(connection)
        if url is None:
            return (
                f"No connection named {connection!r}. Connections: {', '.join(self.connections)}."
            )
        if _database(url) in _FILE_DATABASES:
            return (
                f"{connection!r} is a database file, {_database_file(url)}: "
                "query it with execute instead, opened read-only."
            )
        if refusal := _refusal(sql, _database(url)):
            return refusal
        path = self._output_path(output)
        if path is None:
            return (
                f"Invalid output {output!r}: give a workspace-relative path ending in .parquet, "
                f"outside {OPENDATASCI_DIRNAME}/."
            )
        env = {key: os.environ[key] for key in _ENV_PASSTHROUGH if key in os.environ}
        env[_URL_VARIABLE] = url
        argv = [str(self.python_env.python_executable), "-I", str(_RUNNER), str(path), sql]
        code, result = await _run_query(argv, env, self.timeout)
        result = self._scrub(result.strip(), url)
        if code != 0:
            return f"Query failed: {result}"
        return f"Saved to {output}: {result}"


def create_database_tools(
    connections: dict[str, str], *, workspace_dir: Path, python_env: BasePythonEnv, timeout: float
) -> list[BaseTool]:
    """Return the tool that queries *connections* (name → SQLAlchemy URL), if there are any."""
    if not connections:
        return []
    return [
        QueryDatabaseTool(
            connections=connections,
            workspace_dir=workspace_dir,
            python_env=python_env,
            timeout=timeout,
        )
    ]
