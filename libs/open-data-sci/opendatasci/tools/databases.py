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
from urllib.parse import unquote, urlsplit

import sqlglot
from langchain_core.tools import BaseTool
from pydantic import BaseModel, model_validator
from sqlglot import exp
from sqlglot.errors import SqlglotError

from opendatasci.python_env.base import BasePythonEnv
from opendatasci.tools.base import OpenDataSciBaseTool
from opendatasci.workspace.base import OPENDATASCI_DIRNAME

_RUNNER = Path(__file__).parent / "_query_runner.py"
_URL_VARIABLE = "OPENDATASCI_DATABASE_URL"
# Not secrets: what is needed to find DuckDB's extensions, certificates and the
# user's own credential files (e.g. ~/.pgpass).
_ENV_PASSTHROUGH = (
    "SYSTEMROOT", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP",  # Windows
    "HOME", "PATH", "LANG", "LC_ALL", "TMPDIR", "SSL_CERT_FILE", "SSL_CERT_DIR",
)  # fmt: skip
# Their SQL can read and write the machine's files, and their files are in the
# workspace anyway, where execute reaches them in the sandbox.
_FILE_DATABASES = frozenset({"sqlite", "duckdb"})
# The servers that can be queried, to DuckDB's and sqlglot's name for them: those DuckDB
# has an extension of its own for, whose read-only connections the server enforces.
_KINDS = {"postgresql": "postgres", "postgres": "postgres", "mysql": "mysql", "mariadb": "mysql"}


def _database(url: str) -> str:
    """The database *url* is for, e.g. ``postgresql`` for ``postgresql://...``, or for
    ``postgresql+psycopg://...``, as SQLAlchemy writes it."""
    return url.split(":", 1)[0].split("+", 1)[0]


def _database_file(url: str) -> str:
    """The file a SQLite or DuckDB URL is for, without its options, which may hold a token."""
    return url.partition(":///")[2].partition("?")[0]


def _offered(connections: dict[str, str]) -> dict[str, str]:
    """Those of *connections* the agent is told about: not the unsupported ones."""
    return {
        name: url
        for name, url in connections.items()
        if _database(url) in _FILE_DATABASES or _database(url) in _KINDS
    }


def _described(name: str, url: str) -> str:
    """The connection *name*, for the agent."""
    database = _database(url)
    if database in _FILE_DATABASES:
        return f"{name} ({database} file {_database_file(url)}: open it with execute instead)"
    return f"{name} ({database})"


# What a statement that reads is, and what it may not contain (``WITH x AS (DELETE ...)``).
_READS = (exp.Query, exp.Values, exp.Show)
_CHANGES = (
    exp.Insert, exp.Update, exp.Delete, exp.Merge, exp.Into,
    exp.Create, exp.Drop, exp.Alter, exp.TruncateTable, exp.Copy,
)  # fmt: skip
# MySQL runs what is in these comments, which the parser skips.
_EXECUTABLE_COMMENT = re.compile(r"/\*M?!")


def _refusal(sql: str, kind: str) -> str | None:
    """Why *sql* may not run on a *kind* of database, for the agent; ``None`` for one
    query that reads.

    The connection is read-only too, but not everything is a change to the server, such
    as writing a file on its machine.
    """
    if kind == "mysql" and _EXECUTABLE_COMMENT.search(sql):
        return "Executable comments (/*! ... */) aren't allowed, so the query didn't run."
    try:
        statements = [s for s in sqlglot.parse(sql, dialect=kind) if s is not None]
    except SqlglotError as exc:
        detail = str(exc).splitlines()[0]
        return f"Can't tell whether this query only reads, so it didn't run: {detail}"
    if len(statements) != 1:
        return "Give exactly one query per call, not a script."
    statement = statements[0]
    if isinstance(statement, exp.Command):  # what sqlglot doesn't look into
        name = str(statement.this).upper()
    else:
        change = statement.find(*_CHANGES)
        if change is None and isinstance(statement, _READS):
            return None
        name = (change or statement).key.upper()
    return (
        f"This tool only reads, with SELECT, WITH or VALUES (and SHOW on MySQL): it doesn't "
        f"allow {name}, and nothing ran. If the task needs the database changed, tell the "
        "user, who can do it themselves."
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
        names = ", ".join(_described(name, url) for name, url in _offered(self.connections).items())
        self.description = f"""\
Run a SQL query on one of the user's databases and save the result to a Parquet file in \
the workspace, then analyse that file with execute (DuckDB, polars, pandas). The query runs \
outside the sandbox with the connection's credentials, which you never see.

Connections: {names}.

Write SQL in the connection's dialect, and select only the rows and columns the task needs: \
filter and aggregate large tables in SQL. One query per call, which may only read: \
SELECT, WITH or VALUES, and SHOW on MySQL. Anything else is refused, EXPLAIN included. \
For the schema, query information_schema.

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
        for secret in {password, unquote(password)} if password else ():
            text = text.replace(secret, "***")
        return text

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
            return f"No connection named {connection!r}. Connections: {', '.join(_offered(self.connections))}."
        if _database(url) in _FILE_DATABASES:
            return (
                f"{connection!r} is a database file, {_database_file(url)}: "
                "query it with execute instead, opened read-only."
            )
        kind = _KINDS.get(_database(url))
        if kind is None:
            return (
                f"{connection!r} is a {_database(url)} database, which isn't supported: only "
                "PostgreSQL and MySQL are. Ask the user to export the data to the workspace."
            )
        if refusal := _refusal(sql, kind):
            return refusal
        path = self._output_path(output)
        if path is None:
            return (
                f"Invalid output {output!r}: give a workspace-relative path ending in .parquet, "
                f"outside {OPENDATASCI_DIRNAME}/."
            )
        url = f"{kind}://{url.partition('://')[2]}"
        env = {key: os.environ[key] for key in _ENV_PASSTHROUGH if key in os.environ}
        env[_URL_VARIABLE] = url
        argv = [str(self.python_env.python_executable), "-I", str(_RUNNER), kind, str(path), sql]
        code, result = await _run_query(argv, env, self.timeout)
        result = self._scrub(result.strip(), url)
        if code != 0:
            return f"Query failed: {result}"
        return f"Saved to {output}: {result}"


def create_database_tools(
    connections: dict[str, str], *, workspace_dir: Path, python_env: BasePythonEnv, timeout: float
) -> list[BaseTool]:
    """Return the tool that queries *connections* (name → URL), if any is supported."""
    if not _offered(connections):
        return []
    return [
        QueryDatabaseTool(
            connections=connections,
            workspace_dir=workspace_dir,
            python_env=python_env,
            timeout=timeout,
        )
    ]
