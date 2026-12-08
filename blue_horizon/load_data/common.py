"""Infrastructure shared by the booking and information loaders.

Holds the repository root helper, the Parent branch connection string lookup,
the agent role regrant step, and the pickle reader. Importing this module has
no database side effects.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, LiteralString, cast

import pandas as pd
from psycopg.sql import SQL

from blue_horizon.config import load_app_config

if TYPE_CHECKING:
    import psycopg
    from psycopg.sql import Composable


def repo_root() -> Path:
    """Return the repository root directory.

    Returns:
        Absolute path two levels above this package.

    """
    return Path(__file__).parents[2]


def get_pgsql_conn_string() -> str:
    """Load the Parent branch's root PGSQL connection string from the environment.

    Deliberately reads ``PGSQL_ROOT_PARENT_DB_URL``, not ``PGSQL_ROOT_DB_URL``:
    `reload_sql_tables` may only run against the Parent branch (see its
    docstring), so its connection string needs a name that can't be confused
    with, or accidentally aliased to, whatever branch a `db_integration` test
    run targets.

    Returns:
        str: The PGSQL connection string stored in PGSQL_ROOT_PARENT_DB_URL.

    Raises:
        RuntimeError: If PGSQL_ROOT_PARENT_DB_URL is unset.

    """
    conn_string = load_app_config().pgsql_root_parent_db_url
    if conn_string is None:
        msg = "PGSQL_ROOT_PARENT_DB_URL is unset."
        raise RuntimeError(msg)
    return conn_string


def regrant_booking_agent_role(conn: psycopg.Connection) -> None:
    """Reapply the `bh_agent_ro`/`bh_agent_rw` grants dropped by table rebuilds.

    `setup_schema` does `DROP TABLE ... CASCADE` on every table it rebuilds,
    which drops any grants that were on it. Without this step, a reload
    silently leaves both booking-agent roles with zero
    privileges on every table until someone notices and reruns the SQL file by
    hand, which is exactly what caused a real `InsufficientPrivilege` failure
    across the whole `db_integration` test suite after a reload with no
    follow-up regrant.

    The exact grants applied are defined once, in
    `regrant_booking_agent_role.sql` next to this module (see that file's
    header for the full per-role rationale); this just executes it so the
    grants can never drift out of sync with a reload again.

    The same script also sets both roles' `statement_timeout` default. A
    rebuild does not drop that, but keeping it here means Parent always
    carries it, and a branch reset copies it to every child branch along
    with the grants.

    Args:
        conn: Active database connection, authenticated as a role with
            GRANT/REVOKE privileges on the affected tables (i.e. the same
            root connection `reload_sql_tables` already uses).

    Raises:
        FileNotFoundError: If `regrant_booking_agent_role.sql` is missing.

    """
    run_sql_file(conn, "regrant_booking_agent_role.sql")


def run_sql_file(
    conn: psycopg.Connection,
    filename: str,
    **params: Composable,
) -> None:
    """Execute a `.sql` file that sits next to this module as one statement.

    Args:
        conn: Active database connection.
        filename: Name of the SQL file in the `load_data` directory.
        **params: Placeholder values for ``SQL.format``. When none are given,
            the text is executed without ``format``, so braces in it stay literal.

    Raises:
        FileNotFoundError: If the file is missing.

    """
    sql_path = Path(__file__).with_name(filename)
    # SQL() requires a LiteralString because it does no escaping -- a
    # deliberate guard against composing untrusted/dynamic SQL text. This
    # text is a repo-committed script read verbatim, not untrusted input, so
    # the cast documents that this is exactly the case the guard is fine with.
    sql_text = cast("LiteralString", sql_path.read_text(encoding="utf-8"))
    query = SQL(sql_text)
    conn.execute(query.format(**params) if params else query)


def read_pickle_dataframe(path: Path) -> pd.DataFrame:
    """Unpickle a data file expected to hold a DataFrame.

    ``pd.read_pickle`` can return any pickled object, including a bare
    ``Series`` -- this checks the loaded value against what every pickle in
    this pipeline is documented to hold, rather than trusting the source
    file's shape.

    Args:
        path: Pickle file to load.

    Returns:
        pd.DataFrame: The unpickled DataFrame.

    Raises:
        FileNotFoundError: If the target file is missing.
        TypeError: If the pickle did not contain a DataFrame.

    """
    df = pd.read_pickle(path)  # noqa: S301
    if not isinstance(df, pd.DataFrame):
        msg = f"Expected a DataFrame in {path}, got {type(df).__name__}"
        raise TypeError(msg)
    return df
