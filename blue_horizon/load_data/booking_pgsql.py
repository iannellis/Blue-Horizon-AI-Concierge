"""Utilities to rebuild the PostgreSQL booking schema (rooms, availability,and booking tables)."""  # noqa: E501

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import TYPE_CHECKING, LiteralString, cast

import psycopg
from psycopg.sql import SQL, Composed, Identifier, Literal

from blue_horizon.config import load_app_config
from blue_horizon.load_data import _repo_root
from blue_horizon.load_data.booking_prepare import (
    CUSTOMERS_COLUMNS,
    ROOM_AVAIL_COLUMNS,
    ROOMS_COLUMNS,
    history_booked_at,
    prepare_accepted_bookings,
    prepare_customers_dataframe,
    prepare_room_availability_dataframe,
    prepare_rooms_dataframe,
    remap_bookings_to_new_customer_ids,
)

if TYPE_CHECKING:
    import datetime as dt
    from collections.abc import Iterable, Sequence

    import pandas as pd


def get_data_path() -> Path:
    """Return the configured booking data path.

    Returns:
        Path: Absolute path to the booking data folder.

    """
    app_config = load_app_config()
    return (_repo_root() / app_config.load_data.booking_pgsql.data_path).resolve()


logging.basicConfig(
    level=logging.INFO,
    stream=sys.stdout,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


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


def build_enum_definition(values: Iterable[str]) -> Composed:
    """Generate an ordered SQL enum definition string.

    Duplicates are dropped, keeping each label's first position.

    Args:
        values: Iterable of enum labels that must be preserved in order.

    Returns:
        Parenthesized, quoted list suitable for CREATE TYPE AS ENUM.

    Raises:
        ValueError: If `values` is empty.

    """
    unique_values = list(dict.fromkeys(values))
    if not unique_values:
        error_msg = "Enum definitions cannot be empty"
        logger.error(error_msg)
        raise ValueError(error_msg)

    values_sql = SQL(", ").join(Literal(value) for value in unique_values)
    return SQL("({values})").format(values=values_sql)


def setup_schema(
    conn: psycopg.Connection,
    *,
    room_type_values: Iterable[str],
    bed_type_values: Iterable[str],
    room_status_values: Iterable[str],
    availability_status_values: Iterable[str],
) -> None:
    """Rebuild rooms, room_availability, customers, bookings, and booking_rooms.

    Runs `schema.sql` (next to this module) as one statement, with its four
    enum-label placeholders filled in via `build_enum_definition`. Every
    table is dropped and recreated with CASCADE -- see that file for the
    full per-table rationale, including why `booking_rooms_no_overlap`
    needs the `btree_gist` extension `reload_sql_tables` creates before
    calling this.

    Deliberately excludes the maintenance-booking-guard trigger --
    `setup_maintenance_booking_guard` installs that separately, after
    pre-existing bookings are loaded (see that function's docstring for
    why).

    Args:
        conn: Active database connection.
        room_type_values: Room type enum labels.
        bed_type_values: Room bed type enum labels.
        room_status_values: Room status enum labels.
        availability_status_values: Room availability status enum labels.

    """
    sql_path = Path(__file__).with_name("schema.sql")
    sql_text = cast("LiteralString", sql_path.read_text(encoding="utf-8"))
    conn.execute(
        SQL(sql_text).format(
            room_type_values=build_enum_definition(room_type_values),
            bed_type_values=build_enum_definition(bed_type_values),
            room_status_values=build_enum_definition(room_status_values),
            availability_status_values=build_enum_definition(
                availability_status_values,
            ),
        ),
    )


def copy_dataframe_into_table(
    conn: psycopg.Connection,
    *,
    table_name: str,
    columns: Sequence[str],
    df: pd.DataFrame,
) -> None:
    """Bulk load a DataFrame into PostgreSQL using ``COPY FROM STDIN``.

    Args:
        conn: Active database connection.
        table_name: Target table name.
        columns: Ordered table columns to populate.
        df: DataFrame containing one column per entry in ``columns``.

    """
    if df.empty:
        logger.warning("No %s records to insert; skipping.", table_name)
        return

    columns_sql = SQL(", ").join(Identifier(column) for column in columns)
    copy_sql = SQL("COPY {table_name} ({columns}) FROM STDIN").format(
        table_name=Identifier(table_name),
        columns=columns_sql,
    )

    with conn.cursor() as cur, cur.copy(copy_sql) as copy:
        for row in df.loc[:, list(columns)].itertuples(index=False, name=None):
            copy.write_row(row)

    logger.info("Inserted %s data.", table_name)


def _insert_bookings_rows(
    cur: psycopg.Cursor, customer_ids: Iterable[int], *, booked_at: dt.datetime,
) -> list[int]:
    """Insert one `bookings` row per pre-existing booking, returning each new id.

    Uses ``executemany(..., returning=True)`` rather than `copy_dataframe_into_table`:
    each row's `booking_id` is generated by the database and is needed
    immediately after to link that booking's `booking_rooms` rows, which a
    plain `COPY` cannot hand back.

    Args:
        cur: Open cursor inside an active connection.
        customer_ids: One customer id per booking to insert, in order.
        booked_at: `booked_at` stamped on every inserted booking.

    Returns:
        list[int]: The new `booking_id` values, in the same order as
        `customer_ids`.

    Raises:
        RuntimeError: If any ``INSERT ... RETURNING`` statement produced no
            row (unreachable in practice: every single-row insert here
            returns exactly one row).

    """
    cur.executemany(
        "INSERT INTO bookings (customer_id, status, booked_at) "
        "VALUES (%s, 'confirmed', %s) RETURNING booking_id;",
        [(customer_id, booked_at) for customer_id in customer_ids],
        returning=True,
    )
    # cur.results() walks the per-statement result sets executemany(returning=True)
    # produced, in submission order.
    booking_ids: list[int] = []
    for result in cur.results():
        row = result.fetchone()
        if row is None:
            msg = "INSERT INTO bookings ... RETURNING booking_id produced no row."
            raise RuntimeError(msg)
        booking_ids.append(row[0])
    return booking_ids


def _set_confirmation_numbers(cur: psycopg.Cursor) -> None:
    """Set a `BH######` confirmation number on every booking that still lacks one.

    Matches `write_ops._confirmation_number`'s format exactly, so a
    pre-existing booking looks indistinguishable from one made through the
    app.

    Args:
        cur: Open cursor inside an active connection.

    """
    cur.execute(
        "UPDATE bookings "
        "SET confirmation_number = 'BH' || lpad(booking_id::text, 6, '0') "
        "WHERE confirmation_number IS NULL;",
    )


def _insert_booking_rooms_rows(
    cur: psycopg.Cursor,
    df_booking_rooms: pd.DataFrame,
) -> None:
    """Insert one `booking_rooms` row per priced, kept room-stay.

    Args:
        cur: Open cursor inside an active connection.
        df_booking_rooms: Rows with `booking_id`, `room_id`, `check_in`,
            `check_out`, `total_amount` columns, in that order.

    """
    cur.executemany(
        "INSERT INTO booking_rooms "
        "(booking_id, room_id, check_in, check_out, total_amount) "
        "VALUES (%s, %s, %s, %s, %s);",
        df_booking_rooms.itertuples(index=False, name=None),
    )


def insert_bookings_data(
    conn: psycopg.Connection, df_bookings: pd.DataFrame, *, booked_at: dt.datetime,
) -> None:
    """Insert pre-existing bookings into `bookings` and `booking_rooms`.

    Every booking is stamped with the same `booked_at`, which the caller
    sets before any booking the app itself can make. Left to the column's
    ``now()`` default, the whole loaded history would read as booked at load
    time, and for the next day would count toward each seeded guest's
    room-night limit as if the guest had just booked it.

    Args:
        conn: Active database connection.
        df_bookings: Accepted, clamped, customer-remapped bookings with
            `customer_id`, `room_id`, `check_in`, `check_out`, `total_amount`
            columns (see `prepare_accepted_bookings` and
            `_remap_and_filter_bookings_to_loaded_customers`).
        booked_at: `booked_at` stamped on every inserted booking.

    """
    if df_bookings.empty:
        logger.warning("No pre-existing bookings to insert; skipping.")
        return

    with conn.cursor() as cur:
        booking_ids = _insert_bookings_rows(
            cur, df_bookings["customer_id"].tolist(), booked_at=booked_at,
        )
        df_bookings = df_bookings.copy()
        df_bookings["booking_id"] = booking_ids
        _set_confirmation_numbers(cur)

        # Selecting a list of column labels always yields a DataFrame; cast
        # past the same __getitem__ stub imprecision noted above.
        df_booking_rooms = cast(
            "pd.DataFrame",
            df_bookings[
                ["booking_id", "room_id", "check_in", "check_out", "total_amount"]
            ],
        ).copy()
        df_booking_rooms["check_in"] = cast(
            "pd.Series", df_booking_rooms["check_in"],
        ).dt.date
        df_booking_rooms["check_out"] = cast(
            "pd.Series", df_booking_rooms["check_out"],
        ).dt.date
        _insert_booking_rooms_rows(cur, df_booking_rooms)

    logger.info("Inserted %s bookings and their booking_rooms.", len(df_bookings))


def _flip_unmatched_booked_rows_to_available(cur: psycopg.Cursor) -> int:
    """Flip `room_availability` rows marked `Booked` with no matching reservation.

    Args:
        cur: Open cursor inside an active connection.

    Returns:
        int: Number of rows flipped to `Available`.

    """
    cur.execute("""
        UPDATE room_availability AS ra
        SET status = 'Available'
        WHERE ra.status = 'Booked'
          AND NOT EXISTS (
            SELECT 1
            FROM booking_rooms AS br
            WHERE br.room_id = ra.room_id
              AND ra.date >= br.check_in
              AND ra.date < br.check_out
          );
        """)
    return cur.rowcount


def _flip_unmatched_available_rows_to_booked(cur: psycopg.Cursor) -> int:
    """Flip `room_availability` rows marked `Available` despite a matching reservation.

    Args:
        cur: Open cursor inside an active connection.

    Returns:
        int: Number of rows flipped to `Booked`.

    """
    cur.execute("""
        UPDATE room_availability AS ra
        SET status = 'Booked'
        WHERE ra.status = 'Available'
          AND EXISTS (
            SELECT 1
            FROM booking_rooms AS br
            WHERE br.room_id = ra.room_id
              AND ra.date >= br.check_in
              AND ra.date < br.check_out
          );
        """)
    return cur.rowcount


def reconcile_room_availability_status(conn: psycopg.Connection) -> None:
    """Reconcile `room_availability.status` against loaded `booking_rooms`, both ways.

    `prepare_accepted_bookings` skips a large share of the source bookings
    (to satisfy `booking_rooms_no_overlap`), so plenty of rows the
    pre-generated `room_availability` table marks `Booked` no longer have a
    matching reservation -- those are flipped to `Available`. `price` is
    already filled in for `Booked` rows in the seed data (see
    `notebooks/eda.ipynb`, which backfills it from the overlapping
    reservations' `total_amount`), so this flip carries a real price forward
    rather than leaving it `NULL`. The reverse direction is checked too: any
    `Available` row that does have a matching `booking_rooms` reservation is
    flipped to `Booked`, with `price` left untouched -- matching how the live
    app books a room (`write_ops.commit_booking` only ever flips `status`, so
    the nightly rate survives a book-then-cancel round trip).

    Args:
        conn: Active database connection.

    """
    with conn.cursor() as cur:
        flipped_to_available = _flip_unmatched_booked_rows_to_available(cur)
        flipped_to_booked = _flip_unmatched_available_rows_to_booked(cur)
    logger.info(
        "Reconciled room_availability against booking_rooms: %s rows set to "
        "Available, %s rows set to Booked.",
        flipped_to_available, flipped_to_booked,
    )


def setup_maintenance_booking_guard(conn: psycopg.Connection) -> None:
    """Create a trigger refusing `booking_rooms` writes that cover a Maintenance night.

    Runs `maintenance_booking_guard.sql` (next to this module) as one
    statement -- see that file for the full rationale, including why
    `reload_sql_tables` installs this only after pre-existing bookings are
    already loaded, rather than as part of `setup_schema`.

    Args:
        conn: Active database connection.

    """
    sql_path = Path(__file__).with_name("maintenance_booking_guard.sql")
    sql_text = cast("LiteralString", sql_path.read_text(encoding="utf-8"))
    conn.execute(SQL(sql_text))


def regrant_booking_agent_role(conn: psycopg.Connection) -> None:
    """Reapply the `bh_agent_ro`/`bh_agent_rw` grants dropped by table rebuilds.

    `setup_schema` does `DROP TABLE ... CASCADE` on every table it rebuilds,
    which drops any grants that were on it. Without this step, a reload
    silently leaves both booking-agent roles with zero
    privileges on every table until someone notices and reruns the SQL file by
    hand — which is exactly what caused a real `InsufficientPrivilege` failure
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
    sql_path = Path(__file__).with_name("regrant_booking_agent_role.sql")
    # SQL() requires a LiteralString because it does no escaping -- a
    # deliberate guard against composing untrusted/dynamic SQL text. This
    # text is a repo-committed script read verbatim, not untrusted input, so
    # the cast documents that this is exactly the case the guard is fine with.
    sql_text = cast("LiteralString", sql_path.read_text(encoding="utf-8"))
    conn.execute(SQL(sql_text))


def reload_sql_tables() -> None:
    """Prepare data and rebuild the room, availability, customer, and booking tables.

    The function reads pickled source data, reconstructs the required enums,
    and inserts records into `rooms` and `room_availability`. It also
    (re)creates `customers`, `bookings`, and `booking_rooms`, and loads all
    three: `customers` gets every source customer (see
    `prepare_customers_dataframe`), with the
    `AppConfig.load_data.booking_pgsql.seeded_customer_count` richest by
    accepted pre-existing booking history remapped to a dense low id range
    and loaded first, so the UI's automated identity picker and the
    eval/stress harnesses' simulated-guest selection keep working unchanged;
    `bookings` and `booking_rooms` get pre-existing
    reservations for every loaded customer (see `prepare_accepted_bookings`),
    clamped to the date range `room_availability` covers and filtered down to
    the maximum non-overlapping subset per room, since `booking_rooms`
    carries a GiST exclusion constraint (see `setup_schema`'s `schema.sql`)
    that makes a double-booking impossible to insert, so this also creates
    the `btree_gist` extension that constraint depends on.

    Loading real bookings can leave `room_availability` rows marked `Booked`
    with no matching `booking_rooms` reservation, or `Available` despite one
    existing; `reconcile_room_availability_status` fixes both directions.
    `setup_maintenance_booking_guard` then adds a trigger refusing any
    `booking_rooms` write that would cover a night `room_availability` marks
    `Maintenance`, as a schema-level backstop alongside the GiST constraint --
    installed only now, after the load above, so it never rejects one of
    these pre-existing bookings itself (see that function's docstring).

    Finally, it reapplies the `bh_agent_ro`/`bh_agent_rw` grants that the
    table rebuilds dropped, via `regrant_booking_agent_role`.

    This function drops and recreates every table it touches, so it must be
    run against a branch's parent, never a branch that gets reset in place —
    otherwise the next reset restores an empty `customers` table and every
    booking fails on a foreign-key violation.
    """
    try:
        conn_string = get_pgsql_conn_string()
        seeded_customer_count = (
            load_app_config().load_data.booking_pgsql.seeded_customer_count
        )
        data_path = get_data_path()
        df_rooms, room_type_values, bed_type_values, room_status_values = (
            prepare_rooms_dataframe(data_path)
        )
        df_availability, availability_status_values = (
            prepare_room_availability_dataframe(data_path)
        )
        df_accepted_bookings = prepare_accepted_bookings(
            data_path, df_rooms, df_availability,
        )
        df_customers, new_customer_id_by_source_id = prepare_customers_dataframe(
            data_path, df_accepted_bookings, seeded_customer_count,
        )
        df_bookings = remap_bookings_to_new_customer_ids(
            df_accepted_bookings, new_customer_id_by_source_id,
        )

        with psycopg.connect(conn_string) as conn:
            conn.execute("SET search_path TO public;")
            conn.execute("CREATE EXTENSION IF NOT EXISTS btree_gist;")
            setup_schema(
                conn,
                room_type_values=room_type_values,
                bed_type_values=bed_type_values,
                room_status_values=room_status_values,
                availability_status_values=availability_status_values,
            )

            copy_dataframe_into_table(
                conn, table_name="rooms", columns=ROOMS_COLUMNS, df=df_rooms,
            )
            copy_dataframe_into_table(
                conn,
                table_name="room_availability",
                columns=ROOM_AVAIL_COLUMNS,
                df=df_availability,
            )
            copy_dataframe_into_table(
                conn,
                table_name="customers",
                columns=CUSTOMERS_COLUMNS,
                df=df_customers,
            )
            insert_bookings_data(
                conn, df_bookings, booked_at=history_booked_at(df_availability),
            )
            reconcile_room_availability_status(conn)
            setup_maintenance_booking_guard(conn)

            regrant_booking_agent_role(conn)
    except Exception:  # pragma: no cover - retries logged
        logger.exception("Failed to rebuild booking tables")
        raise


if __name__ == "__main__":
    reload_sql_tables()
