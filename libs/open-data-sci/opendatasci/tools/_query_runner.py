"""Run one SQL query for the ``query_database`` tool and save the result as Parquet.

Runs with the agent's Python environment, outside the sandbox, so it can reach
the database: ``python -I _query_runner.py OUTPUT SQL``, with the connection's
SQLAlchemy URL in ``OPENDATASCI_DATABASE_URL``. It imports only what that
environment has, never the ``opendatasci`` package.
"""

import os
import sys

_MISSING = (
    "Missing package {name!r}: install sqlalchemy and the database's driver with "
    "install_from_pypi (see the python-environment skill's database reference)."
)


def main(output: str, sql: str) -> int:
    try:
        import pandas as pd

        # In the agent's environment, not this package's.
        from sqlalchemy import create_engine  # type: ignore[import-not-found]
        from sqlalchemy.exc import NoSuchModuleError  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        print(_MISSING.format(name=exc.name))
        return 1
    try:
        engine = create_engine(os.environ["OPENDATASCI_DATABASE_URL"])
        try:
            # Never committed: whatever the query changes is rolled back on close.
            with engine.connect() as connection:
                # As written: a colon or a percent sign in it is no parameter.
                as_written = connection.execution_options(no_parameters=True)
                frame = pd.read_sql_query(sql, as_written)
        finally:
            engine.dispose()
        os.makedirs(os.path.dirname(output), exist_ok=True)
        frame.to_parquet(output, index=False)
    except ModuleNotFoundError as exc:
        print(_MISSING.format(name=exc.name))
        return 1
    except NoSuchModuleError as exc:
        print(f"{exc}. Install the database's SQLAlchemy dialect with install_from_pypi.")
        return 1
    except Exception as exc:  # noqa: BLE001 - the agent needs the database's own message
        print(f"{type(exc).__name__}: {exc}")
        return 1
    print(f"{len(frame)} rows, {len(frame.columns)} columns")
    print(frame.dtypes.to_string())
    print(frame.head(5).to_string(max_colwidth=40))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
