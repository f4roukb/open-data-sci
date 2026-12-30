# Python Environment — Database Connectivity

Code run with `execute` **cannot reach database servers** — drivers connect directly, not through the sandbox's web proxy, and the credentials stay outside the sandbox — so in `execute` only DuckDB (and SQLite, built into Python) work, on database files in the workspace.

To query a database server, use the `query_database` tool when it is offered: it runs your SQL against a connection the user configured, outside the sandbox, and saves the result as Parquet in the workspace for DuckDB, polars or pandas. It needs `sqlalchemy` plus the connection's driver, installed with `install_from_pypi`:

- PostgreSQL (Redshift, Aurora, Neon): `sqlalchemy`, `psycopg[binary]`
- MySQL / MariaDB: `sqlalchemy`, `pymysql`
- Snowflake: `sqlalchemy`, `snowflake-sqlalchemy`
- BigQuery: `sqlalchemy`, `sqlalchemy-bigquery`
- ClickHouse: `sqlalchemy`, `clickhouse-connect`
- SQL Server: `sqlalchemy`, `pymssql`
- Oracle: `sqlalchemy`, `oracledb`
- Trino: `trino[sqlalchemy]`

Without the tool (no connection configured), ask the user to configure one, or to export the tables into the workspace (Parquet preferred) and query those with DuckDB.

### DuckDB
- When: SQL over local files — query CSV, Parquet and JSON in place, join them, and aggregate tables larger than memory; also queries pandas and polars DataFrames by name
- Package: `duckdb` (import `duckdb`) — preinstalled
- Docs: https://duckdb.org/docs/stable/clients/python/overview
- Popular extras: `all` (optional integrations such as pandas, polars and pyarrow)

### SQLAlchemy
- When: one interface to any SQL database — engines, connection pooling, and `pandas.read_sql` / `DataFrame.to_sql`; pair it with a driver below
- Package: `sqlalchemy` (import `sqlalchemy`)
- Docs: https://docs.sqlalchemy.org/en/latest/
- Popular extras: `postgresql-psycopg` (PostgreSQL via psycopg 3), `pymysql` (MySQL), `asyncio`, `mssql-pyodbc` (SQL Server), `oracle-oracledb` (Oracle)

### snowflake-sqlalchemy
- When: the SQLAlchemy dialect for Snowflake (`snowflake://` URLs), e.g. for `query_database`
- Package: `snowflake-sqlalchemy` (import `snowflake.sqlalchemy`)
- Docs: https://docs.snowflake.com/en/developer-guide/python-connector/sqlalchemy
- Popular extras: `pandas` (bulk `write_pandas` uploads)

### sqlalchemy-bigquery
- When: the SQLAlchemy dialect for BigQuery (`bigquery://` URLs), e.g. for `query_database`
- Package: `sqlalchemy-bigquery` (import `sqlalchemy_bigquery`)
- Docs: https://googleapis.dev/python/sqlalchemy-bigquery/latest/
- Popular extras: `bqstorage` (fast Storage API reads for large results), `geography`

### psycopg
- When: PostgreSQL (and Postgres-compatible: Redshift, Aurora, Neon) — direct queries, server-side cursors, fast `COPY` bulk loads
- Package: `psycopg` (import `psycopg`)
- Docs: https://www.psycopg.org/psycopg3/docs/
- Popular extras: `binary` (prebuilt C speedups, no compiler needed), `pool` (connection pooling), `c`

### PyMySQL
- When: MySQL and MariaDB, pure Python, so it installs anywhere
- Package: `pymysql` (import `pymysql`)
- Docs: https://pymysql.readthedocs.io/en/latest/
- Popular extras: `rsa` (sha256/caching_sha2 authentication), `ed25519` (MariaDB ed25519 authentication)

### Snowflake Connector
- When: querying Snowflake and fetching results straight into pandas (`fetch_pandas_all`)
- Package: `snowflake-connector-python` (import `snowflake.connector`)
- Docs: https://docs.snowflake.com/en/developer-guide/python-connector/python-connector
- Popular extras: `pandas` (DataFrame fetch and `write_pandas`), `pyarrow`

### Google BigQuery client
- When: querying BigQuery and loading results into DataFrames (`query(...).to_dataframe()`)
- Package: `google-cloud-bigquery` (import `google.cloud.bigquery`)
- Docs: https://docs.cloud.google.com/python/docs/reference/bigquery/latest
- Popular extras: `pandas` (DataFrame results), `bqstorage` (fast Storage API reads for large results), `all`

### ClickHouse Connect
- When: querying ClickHouse over HTTP with results as pandas, polars or Arrow
- Package: `clickhouse-connect` (import `clickhouse_connect`)
- Docs: https://clickhouse.com/docs/integrations/language-clients/python/index
- Popular extras: `pandas`, `polars`, `arrow`, `sqlalchemy` (dialect), `async`

### pymssql
- When: Microsoft SQL Server (`mssql+pymssql://` URLs), without an ODBC driver to install
- Package: `pymssql` (import `pymssql`)
- Docs: https://pymssql.readthedocs.io/en/stable/
- Popular extras: none

### python-oracledb
- When: Oracle Database (`oracle+oracledb://` URLs), without Oracle's client libraries
- Package: `oracledb` (import `oracledb`)
- Docs: https://python-oracledb.readthedocs.io/en/latest/
- Popular extras: none in common use

### Trino
- When: Trino clusters (`trino://` URLs)
- Package: `trino` (import `trino`)
- Docs: https://github.com/trinodb/trino-python-client
- Popular extras: `sqlalchemy` (the SQLAlchemy dialect)
