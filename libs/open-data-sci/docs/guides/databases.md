# Databases

A desktop agent can query your PostgreSQL and MySQL databases. Give each one a name and a URL:

```python
import os

from opendatasci import OpenDataSciConfig, create_desktop_agent
from opendatasci.configs import DesktopConfig

config = OpenDataSciConfig(
    desktop=DesktopConfig(
        database_connections={
            "sales": os.environ["SALES_DATABASE_URL"],
            "events": os.environ["EVENTS_DATABASE_URL"],
        }
    )
)

async with create_desktop_agent("analysis/", config=config) as agent:
    ...
```

A URL looks like `postgresql://analyst:password@db.internal:5432/sales`, or `mysql://` for MySQL and MariaDB. Percent-encode special characters in the password: `@` is `%40`.

You can also set them all with the `OPENDATASCI_DATABASE_CONNECTIONS` environment variable, as JSON: `{"sales": "postgresql://..."}`.

**Connect as a user who can only read.** The agent's queries are checked, as described below, but the database's own permissions are the real protection.

## What the agent can do

The agent writes the SQL, and its `query_database` tool runs it:

- **Only queries that read.** The tool accepts one `SELECT`, `WITH` or `VALUES` query at a time, and `SHOW` on MySQL. It refuses anything else, and opens the connection read-only.
- **The credentials stay hidden.** The agent sees the names of your connections, never their URLs. Queries run outside the [sandbox](sandbox-limits.md), where its other code can't reach your databases.
- **Results are files.** Each result is saved in the workspace as a Parquet file, which the agent then analyses.

A query may take as long as a command: 30 minutes, unless you change [`code_exec_timeout`](settings.md#desktop).

The tool uses DuckDB, which downloads its extension for your database the first time.

## Other databases

- **SQLite and DuckDB files** need no connection. Put the file in the workspace, and the agent queries it directly.
- **For any other database,** export the tables you need to the workspace, or connect an [MCP server](mcp-servers.md) for it.
