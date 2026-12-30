"""Run one SQL query for the ``query_database`` tool and save the result as Parquet.

Runs with the agent's Python environment, outside the sandbox, so it can reach
the database: ``python -I _query_runner.py KIND OUTPUT SQL``, where KIND is
``postgres`` or ``mysql``, with the connection's URL in ``OPENDATASCI_DATABASE_URL``.
It imports only what that environment has, never the ``opendatasci`` package.
"""

import os
import sys


def _literal(text: str) -> str:
    return "'" + text.replace("'", "''") + "'"


def main(kind: str, output: str, sql: str) -> int:
    try:
        # In the agent's environment, not this package's.
        import duckdb  # type: ignore[import-not-found]

        # DuckDB's own extensions only, which it downloads once and checks the signature of.
        with duckdb.connect(config={"allow_community_extensions": "false"}) as connection:
            connection.execute(f"INSTALL {kind}")
            connection.execute(f"LOAD {kind}")
            # Read-only: the server itself then refuses changes, even by a function the
            # query calls.
            url = _literal(os.environ["OPENDATASCI_DATABASE_URL"])
            connection.execute(f"ATTACH {url} AS source (TYPE {kind}, READ_ONLY)")
            # The database runs the SQL as written. DuckDB, which could reach the machine's
            # files, sees only a string. What is added ends a comment on its last
            # line; DuckDB would trim a new line alone.
            query = _literal(sql.strip().rstrip(";") + "\n/**/")
            os.makedirs(os.path.dirname(output), exist_ok=True)
            connection.execute(
                f"COPY (SELECT * FROM {kind}_query('source', {query})) "
                f"TO {_literal(output)} (FORMAT parquet)"
            )
            result = connection.read_parquet(output)
            print(f"{len(result)} rows, {len(result.columns)} columns")
            for name, column_type in zip(result.columns, result.types):
                print(f"{name}: {column_type}")
            print(result.limit(5).df().to_string(max_colwidth=40))
    except Exception as exc:  # noqa: BLE001 - the agent needs the database's own message
        print(f"{type(exc).__name__}: {exc}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
