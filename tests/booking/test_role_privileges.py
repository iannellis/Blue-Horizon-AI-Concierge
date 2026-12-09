"""Tests that `bh_agent_ro` and `bh_agent_rw` hold exactly their intended grants.

Connects to a real Postgres as each role and compares its full effective table
privileges to the contract in `regrant_booking_agent_role.sql`, so an extra
grant fails as surely as a missing one.

Marked `db_integration`; see `.github/workflows/ci.yml`.
"""
# ruff: noqa: S101

from __future__ import annotations

import os
from collections import defaultdict
from typing import TYPE_CHECKING, Any, cast

import psycopg
import pytest
from psycopg.rows import dict_row

if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db_integration

_TABLES = (
    "rooms",
    "room_availability",
    "info_docs",
    "customers",
    "bookings",
    "booking_rooms",
)
_PRIVILEGES = ("SELECT", "INSERT", "UPDATE", "DELETE")

_PRIVILEGE_PROBE_SQL = """
SELECT t AS table_name, p AS privilege
FROM unnest(%s::text[]) AS t, unnest(%s::text[]) AS p
WHERE has_table_privilege('public.' || t, p)
"""

_RO_GRANTS = {
    "rooms": {"SELECT"},
    "room_availability": {"SELECT"},
    "info_docs": {"SELECT"},
}
_RW_GRANTS = {
    "rooms": {"SELECT"},
    "customers": {"SELECT"},
    "room_availability": {"SELECT", "UPDATE"},
    "bookings": {"SELECT", "INSERT", "UPDATE"},
    "booking_rooms": {"SELECT", "INSERT", "UPDATE", "DELETE"},
}


@pytest.fixture
def ro_conn() -> Iterator[psycopg.Connection[Any]]:
    """Yield an autocommit connection authenticated as `bh_agent_ro`.

    Yields:
        An open connection using `PGSQL_RO_DB_URL`.

    """
    with _connect("PGSQL_RO_DB_URL") as conn:
        yield conn


@pytest.fixture
def rw_conn() -> Iterator[psycopg.Connection[Any]]:
    """Yield an autocommit connection authenticated as `bh_agent_rw`.

    Yields:
        An open connection using `PGSQL_RW_DB_URL`.

    """
    with _connect("PGSQL_RW_DB_URL") as conn:
        yield conn


def _connect(url_env_var: str) -> psycopg.Connection[Any]:
    """Open a sync autocommit connection from a URL in the environment.

    Args:
        url_env_var: Name of the environment variable holding the DSN.

    Returns:
        An open `psycopg.Connection` yielding dict rows.

    """
    # The cast works around pyright failing to infer Row from row_factory.
    conn = cast(
        "psycopg.Connection[Any]",
        psycopg.connect(os.environ[url_env_var], row_factory=cast("Any", dict_row)),
    )
    conn.autocommit = True
    return conn


def _granted_privileges(conn: psycopg.Connection[Any]) -> dict[str, set[str]]:
    """Read the connected role's effective privileges on every probed table.

    Uses `has_table_privilege()`, which resolves role membership like a real
    statement would.

    Args:
        conn: Open connection to probe.

    Returns:
        Mapping of table name to the privileges held; ungranted tables are absent.

    """
    granted: dict[str, set[str]] = defaultdict(set)
    with conn.cursor() as cur:
        cur.execute(_PRIVILEGE_PROBE_SQL, (list(_TABLES), list(_PRIVILEGES)))
        for row in cur.fetchall():
            granted[row["table_name"]].add(row["privilege"])
    return dict(granted)


class TestReadOnlyRolePrivileges:
    """`bh_agent_ro`, the only role the model's `search_rooms` tool uses."""

    def test_grants_are_exactly_the_contract(
        self, ro_conn: psycopg.Connection[Any],
    ) -> None:
        """Only SELECT on hotel tables; no guest-data table is reachable."""
        assert _granted_privileges(ro_conn) == _RO_GRANTS

    def test_update_is_refused_by_postgres(
        self, ro_conn: psycopg.Connection[Any],
    ) -> None:
        """A live write attempt is refused by the database itself."""
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            ro_conn.transaction(),
            ro_conn.cursor() as cur,
        ):
            cur.execute(
                "UPDATE room_availability SET status = status WHERE room_id = -1",
            )

    def test_cross_table_read_is_refused_by_postgres(
        self, ro_conn: psycopg.Connection[Any],
    ) -> None:
        """A live read of `customers` is refused by the database itself."""
        with (
            pytest.raises(psycopg.errors.InsufficientPrivilege),
            ro_conn.cursor() as cur,
        ):
            cur.execute("SELECT * FROM customers LIMIT 1")


class TestReadWriteRolePrivileges:
    """`bh_agent_rw`, used only by server-side `write_ops`, never the model."""

    def test_grants_are_exactly_the_contract(
        self, rw_conn: psycopg.Connection[Any],
    ) -> None:
        """Booking writes are allowed; `bookings` is never deleted from."""
        assert _granted_privileges(rw_conn) == _RW_GRANTS
