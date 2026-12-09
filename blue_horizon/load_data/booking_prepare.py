"""Pure pandas preparation of the booking data pickles for the PostgreSQL loader.

Nothing here touches a database: every function reads a source pickle or a
DataFrame and returns a validated, load-ready DataFrame, so the module is unit
testable without PostgreSQL. `blue_horizon.load_data.booking_pgsql` owns the SQL
side and calls these functions.
"""

from __future__ import annotations

import datetime as dt
import logging
from typing import TYPE_CHECKING, cast

import pandas as pd
import pandera.pandas as pa

from blue_horizon.load_data.common import read_pickle_dataframe

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

logger = logging.getLogger(__name__)


ROOMS_COLUMNS: Sequence[str] = [
    "room_id",
    "room_number",
    "floor",
    "type",
    "square_feet",
    "basic_amenities",
    "additional_amenities",
    "max_occupancy",
    "bed_type",
    "view_type",
    "accessibility",
    "status",
    "last_renovation",
    "base_rate",
    "max_rate",
]

ROOM_AVAIL_COLUMNS: Sequence[str] = [
    "room_id",
    "room_number",
    "date",
    "status",
    "price",
    "max_occupancy",
]

CUSTOMERS_COLUMNS: Sequence[str] = [
    "customer_id",
    "first_name",
    "last_name",
]


# Only the columns the loader reads. Nullable where the `schema.sql` column is;
# `price` may be null in the source, and `_sum_nightly_prices` rejects any
# booked night that has none.
_ROOMS_SCHEMA = pa.DataFrameSchema(
    columns={
        "room_id": pa.Column(str),
        "room_number": pa.Column(int),
        "floor": pa.Column(int),
        "type": pa.Column(str),
        "square_feet": pa.Column(float, nullable=True),
        "basic_amenities": pa.Column(nullable=True),
        "additional_amenities": pa.Column(nullable=True),
        "max_occupancy": pa.Column(float, nullable=True),
        "bed_type": pa.Column(str),
        "view_type": pa.Column(nullable=True),
        "accessibility": pa.Column(bool, nullable=True),
        "status": pa.Column(str),
        "last_renovation": pa.Column(str, nullable=True),
        "base_rate": pa.Column(float, nullable=True),
        "max_rate": pa.Column(float, nullable=True),
    },
    coerce=True,
)
_AVAILABILITY_SCHEMA = pa.DataFrameSchema(
    columns={
        "room_id": pa.Column(str),
        "room_number": pa.Column(int),
        "date": pa.Column("datetime64[ns]"),
        "status": pa.Column(str),
        "price": pa.Column(float, nullable=True),
        "max_occupancy": pa.Column(float, nullable=True),
    },
    coerce=True,
)
_BOOKINGS_SCHEMA = pa.DataFrameSchema(
    columns={
        "customer_id": pa.Column(int),
        "room_number": pa.Column(int),
        "check_in": pa.Column("datetime64[ns]"),
        "check_out": pa.Column("datetime64[ns]"),
    },
    index=pa.Index(str, unique=True),
    coerce=True,
)
# The unique index is the source id `customers.pkl` is joined on.
_CUSTOMERS_SCHEMA = pa.DataFrameSchema(
    columns={"first_name": pa.Column(str), "last_name": pa.Column(str)},
    index=pa.Index(int, unique=True),
    coerce=True,
)


def prepare_rooms_dataframe(
    data_path: Path,
) -> tuple[pd.DataFrame, list[str], list[str], list[str]]:
    """Load, normalize, and prune rooms data for insertion.

    Args:
        data_path: Directory containing rooms.pkl.

    Returns:
        Tuple containing the prepared DataFrame followed by lists of unique room types,
        bed types, and statuses (in discovery order).

    """
    rooms_path = data_path / "rooms.pkl"
    df = _read_validated(rooms_path, _ROOMS_SCHEMA)
    # pandas-stubs' DataFrame.__getitem__(str) overloads also allow a
    # DataFrame back, to cover duplicate-labelled columns -- not a case that
    # applies to this fixed, flat column layout.
    df["room_id"] = _normalize_room_id_series(cast("pd.Series", df["room_id"]))

    room_types = df["type"].unique().tolist()
    room_bed_types = df["bed_type"].unique().tolist()
    room_statuses = df["status"].unique().tolist()

    df = df.loc[:, ROOMS_COLUMNS]

    return df, room_types, room_bed_types, room_statuses


def prepare_room_availability_dataframe(
    data_path: Path,
) -> tuple[pd.DataFrame, list[str]]:
    """Load and normalize room availability records for the database.

    Args:
        data_path: Directory containing room_availability.pkl.

    Returns:
        Tuple with the prepared availability DataFrame and a list of unique statuses.

    """
    availability_path = data_path / "room_availability.pkl"
    df = _read_validated(availability_path, _AVAILABILITY_SCHEMA)
    # pandas-stubs' DataFrame.__getitem__(str) overloads also allow a
    # DataFrame back, to cover duplicate-labelled columns -- not a case that
    # applies to this fixed, flat column layout.
    df["room_id"] = _normalize_room_id_series(cast("pd.Series", df["room_id"]))

    availability_statuses = df["status"].unique().tolist()
    df = df.loc[:, ROOM_AVAIL_COLUMNS]

    return df, availability_statuses


def _read_validated(path: Path, schema: pa.DataFrameSchema) -> pd.DataFrame:
    """Read a source pickle and validate it against its schema.

    Args:
        path: Pickle file to load.
        schema: Pandera schema the frame must satisfy; it also coerces dtypes.

    Returns:
        pd.DataFrame: The validated, coerced DataFrame.

    Raises:
        FileNotFoundError: If the file is missing.
        TypeError: If the pickle does not hold a DataFrame.
        pandera.errors.SchemaErrors: If a column is missing, null where it
            may not be, or not coercible to its type.

    """
    return schema.validate(read_pickle_dataframe(path), lazy=True)


def _normalize_room_id_series(room_ids: pd.Series) -> pd.Series:
    """Convert source room IDs like ``RM101`` into integer IDs.

    Args:
        room_ids: Source room ID series.

    Returns:
        pd.Series: Integer room IDs.

    """
    return room_ids.astype(str).str[2:].astype(int)


def prepare_accepted_bookings(
    data_path: Path,
    df_rooms: pd.DataFrame,
    df_availability: pd.DataFrame,
) -> pd.DataFrame:
    """Load pre-existing bookings and keep the maximal non-overlapping, in-range subset.

    Every row is loaded as a `confirmed` booking regardless of the source
    `booking_status` (including rows the source data marked `Cancelled`),
    since the pre-generated `room_availability` table already marks those
    rooms/dates `Booked` on account of these reservations. `booking_rooms`
    carries the `booking_rooms_no_overlap` GiST exclusion constraint (see
    `setup_schema`'s `schema.sql`), and the source data does have
    overlapping stays for a given room, so `_select_non_overlapping_bookings`
    keeps only the maximum non-overlapping subset per room before anything
    is inserted.

    Args:
        data_path: Directory containing room_bookings.pkl.
        df_rooms: Prepared rooms data (see `prepare_rooms_dataframe`).
        df_availability: Prepared availability data (see
            `prepare_room_availability_dataframe`).

    Returns:
        pd.DataFrame: Accepted bookings with `source_booking_id`,
        `customer_id` (still the source pickle's ids, not yet remapped to the
        loaded `customers` table -- see `prepare_customers_dataframe`),
        `room_id`, `check_in`, `check_out`, and `total_amount` columns.
        `total_amount` is recomputed from nightly prices (see
        `_sum_nightly_prices`).

    Raises:
        ValueError: If a booking names an unknown room, or a kept night has
            no price.

    """
    bookings_path = data_path / "room_bookings.pkl"
    df_bookings = _read_validated(bookings_path, _BOOKINGS_SCHEMA)
    # The pickle's index holds source ids like "BK000001". Keep it under its
    # own name -- the DB-generated `bookings.booking_id` is a different value.
    df_bookings = df_bookings.reset_index(names="source_booking_id")
    df_bookings = _map_booking_room_ids(df_bookings, df_rooms)
    df_bookings = _clamp_booking_dates_to_availability(df_bookings, df_availability)

    accepted_mask = _select_non_overlapping_bookings(df_bookings)
    accepted = df_bookings.loc[accepted_mask].reset_index(drop=True)
    accepted["total_amount"] = _sum_nightly_prices(accepted, df_availability)
    logger.info(
        "%s of %s in-range pre-existing bookings kept (%s skipped for "
        "overlapping another kept booking on the same room).",
        len(accepted), len(df_bookings), len(df_bookings) - len(accepted),
    )
    return accepted


def _map_booking_room_ids(
    df_bookings: pd.DataFrame,
    df_rooms: pd.DataFrame,
) -> pd.DataFrame:
    """Map each booking's `room_number` to the `room_id` primary key `rooms` uses.

    Args:
        df_bookings: Bookings with a `room_number` column.
        df_rooms: Prepared rooms data (see `prepare_rooms_dataframe`), with
            `room_number` and `room_id` columns.

    Returns:
        pd.DataFrame: `df_bookings` with an added integer `room_id` column.

    Raises:
        ValueError: If any `room_number` has no matching `room_id`.

    """
    room_id_by_number = dict(
        zip(
            cast("pd.Series", df_rooms["room_number"]),
            cast("pd.Series", df_rooms["room_id"]),
            strict=True,
        ),
    )
    df_bookings = df_bookings.copy()
    df_bookings["room_id"] = cast(
        "pd.Series", df_bookings["room_number"],
    ).map(room_id_by_number)
    if bool(cast("pd.Series", df_bookings["room_id"]).isna().any()):
        msg = "Some pre-existing bookings reference an unknown room_number."
        raise ValueError(msg)
    df_bookings["room_id"] = df_bookings["room_id"].astype(int)
    return df_bookings


def _clamp_booking_dates_to_availability(
    df_bookings: pd.DataFrame,
    df_availability: pd.DataFrame,
) -> pd.DataFrame:
    """Drop bookings entirely outside `room_availability`'s date range, clamp the rest.

    The source booking data spans a wider date range than the pre-generated
    `room_availability` table does. Rows are dropped or clamped here, before
    the overlap resolution below, so nothing needs later reconciliation
    against dates `room_availability` was never generated for.

    Args:
        df_bookings: Bookings with `check_in`/`check_out` columns.
        df_availability: Prepared availability data (see
            `prepare_room_availability_dataframe`).

    Returns:
        pd.DataFrame: Bookings within range, with `check_in`/`check_out`
        clamped to `room_availability`'s covered dates.

    """
    min_date, max_date = _availability_date_bounds(df_availability)
    out_of_range = (df_bookings["check_out"] <= min_date) | (
        df_bookings["check_in"] >= max_date
    )
    # Series[bool].sum() resolves to a scalar at runtime; cast past the
    # pandas-stubs overload imprecision, as in `remap_bookings_to_new_customer_ids`.
    dropped = int(cast("int", out_of_range.sum()))
    df_bookings = df_bookings.loc[~out_of_range].copy()
    # No pandas-stubs package is installed (pandas ships no bundled stubs for
    # this method either), so type checkers fall back to their own bundled
    # typeshed snapshot of pandas-stubs -- and CLI pyright and Pylance's
    # bundled pyright disagree on that snapshot's version. A scalar
    # Timestamp bound is correct, ordinary pandas usage for a datetime64
    # Series.clip() at runtime; suppressed rather than contorted to satisfy
    # an incomplete stub.
    df_bookings["check_in"] = df_bookings["check_in"].clip(
        lower=min_date,  # pyright: ignore[reportCallIssue, reportArgumentType]
    )
    df_bookings["check_out"] = df_bookings["check_out"].clip(
        upper=max_date, # pyright: ignore[reportCallIssue, reportArgumentType]
    )
    logger.info(
        "Dropped %s pre-existing bookings entirely outside room_availability's "
        "covered range [%s, %s); clamped check_in/check_out on the remaining "
        "%s rows to that range.",
        dropped, min_date.date(), max_date.date(), len(df_bookings),
    )
    return df_bookings


def _availability_date_bounds(
    df_availability: pd.DataFrame,
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """Return the half-open ``[min_date, max_date)`` range `room_availability` covers.

    Args:
        df_availability: Prepared availability data (see
            `prepare_room_availability_dataframe`), with a `date` column.

    Returns:
        Tuple of the earliest covered date and the exclusive end of the
        covered range (one day past the latest covered date).

    """
    dates = pd.to_datetime(df_availability["date"])
    return dates.min(), dates.max() + pd.Timedelta(days=1)


def _select_non_overlapping_bookings(df: pd.DataFrame) -> pd.Series:
    """Keep the maximum non-overlapping subset of bookings, per room.

    Sorts each room's rows by ``check_out`` and greedily keeps a row whenever
    its ``check_in`` is on or after the ``check_out`` of the last row kept for
    that room. Once sorted, kept intervals for a room are automatically
    ordered by both ``check_in`` and ``check_out``, so comparing only against
    the most recently kept row (rather than every row kept so far) is enough
    to catch any overlap. Sorting by ``check_out`` is the classic
    interval-scheduling greedy: it maximizes the number of rows kept, which
    sorting by ``check_in`` -- or leaving rows in source order -- does not
    guarantee.

    Args:
        df: Bookings with ``room_id``, ``check_in``, and ``check_out``
            columns.

    Returns:
        pd.Series: Boolean mask aligned to `df`'s index, True for rows to
        keep.

    """
    sorted_df = df.sort_values(["room_id", "check_out"])
    last_check_out: dict[int, pd.Timestamp] = {}
    keep = []
    for room_id, check_in, check_out in zip(
        sorted_df["room_id"], sorted_df["check_in"], sorted_df["check_out"],
        strict=True,
    ):
        room_last_check_out = last_check_out.get(room_id)
        kept = room_last_check_out is None or check_in >= room_last_check_out
        keep.append(kept)
        if kept:
            last_check_out[room_id] = check_out
    return pd.Series(keep, index=sorted_df.index).reindex(df.index)


def _sum_nightly_prices(
    df_bookings: pd.DataFrame,
    df_availability: pd.DataFrame,
) -> pd.Series:
    """Price each booking as the sum of its nights' `room_availability.price`.

    The source `total_amount` is not used: it covers the stay before
    `_clamp_booking_dates_to_availability` shortened it, and does not always
    match the nightly prices even when unclamped. A whole-stay cancel refunds
    the stored total while a trim refunds nightly prices, so both must agree.

    Args:
        df_bookings: Bookings with `room_id`, `check_in`, `check_out`.
        df_availability: Prepared availability data with `room_id`, `date`,
            and `price` columns.

    Returns:
        pd.Series: Total price per booking, aligned to `df_bookings`' index.

    Raises:
        ValueError: If any booked night has no price.

    """
    nights = df_bookings.loc[:, ["room_id"]].copy()
    nights["date"] = [
        pd.date_range(check_in, check_out, freq="D", inclusive="left")
        for check_in, check_out in zip(
            df_bookings["check_in"], df_bookings["check_out"], strict=True,
        )
    ]
    nights = nights.explode("date").reset_index(names="booking_index")
    nights["date"] = pd.to_datetime(nights["date"])
    prices = cast("pd.DataFrame", df_availability[["room_id", "date", "price"]])
    prices = prices.assign(date=pd.to_datetime(prices["date"]))
    priced = nights.merge(prices, on=["room_id", "date"], how="left")
    if bool(priced["price"].isna().any()):
        msg = "Some pre-existing booking nights have no room_availability price."
        raise ValueError(msg)
    totals = priced.groupby("booking_index")["price"].sum().round(2)
    return totals.reindex(df_bookings.index)


def history_booked_at(df_availability: pd.DataFrame) -> dt.datetime:
    """Return the `booked_at` to stamp on every loaded pre-existing booking.

    Midnight UTC on the first date `room_availability` covers. The source
    data records no booking time, and this is fixed by the data rather than
    by when the load runs, so it is the same on every reload and always
    falls outside the room-night limit's window.

    Args:
        df_availability: Prepared availability data (see
            `prepare_room_availability_dataframe`), with a `date` column.

    Returns:
        dt.datetime: The timezone-aware `booked_at`.

    """
    min_date, _ = _availability_date_bounds(df_availability)
    return dt.datetime.combine(min_date.date(), dt.time(), tzinfo=dt.UTC)


def prepare_customers_dataframe(
    data_path: Path,
    df_accepted_bookings: pd.DataFrame,
    seeded_customer_count: int,
) -> tuple[pd.DataFrame, dict[int, int]]:
    """Load every customer; remap the richest customers to a dense id block.

    Every customer in `customers.pkl` is loaded, not just
    `seeded_customer_count` of them: most accepted pre-existing bookings
    belong to a customer outside any small subset (see
    `_select_richest_customer_ids`), so loading only a subset leaves too many
    rooms marked `Available` once `reconcile_room_availability_status` runs. The
    `seeded_customer_count` customers with the richest booking history are
    still singled out, remapped to a dense id range
    ``[1, seeded_customer_count]`` (assigned in ascending source-id order),
    and loaded first, because `eval/stress/workload.py` and
    `eval/langsmith_target/target.py` both pick a simulated guest identity by
    assuming exactly that contiguous range, and the UI's automated identity
    picker (`blue_horizon.agents.booking.queries.list_customers`) should
    offer guests with real booking history to demo against. Every other
    customer is appended after them, remapped to a unique id starting at
    ``seeded_customer_count + 1`` (also in ascending source-id order, for
    reproducibility). Every consumer of this range must be passed the *same*
    `seeded_customer_count` -- see
    `AppConfig.load_data.booking_pgsql.seeded_customer_count`'s docstring for
    why this is a config value rather than a constant private to this
    module.

    Args:
        data_path: Directory containing customers.pkl.
        df_accepted_bookings: Accepted bookings (see
            `prepare_accepted_bookings`), used only to rank customers by
            booking count.
        seeded_customer_count: Number of richest customers to remap into the
            dense low id block. Should be
            `AppConfig.load_data.booking_pgsql.seeded_customer_count` in
            every real call, so it stays in sync with every other reader of
            that range.

    Returns:
        A tuple of the prepared customers DataFrame (columns matching
        `CUSTOMERS_COLUMNS`, the richest `seeded_customer_count` first,
        already using the new ids) and the
        ``{source customer_id: new customer_id}`` remap for every loaded
        customer, for `remap_bookings_to_new_customer_ids` to apply to the
        bookings themselves.

    """
    richest_ids = _select_richest_customer_ids(
        df_accepted_bookings, seeded_customer_count,
    )

    customers_path = data_path / "customers.pkl"
    df = _read_validated(customers_path, _CUSTOMERS_SCHEMA)

    richest_set = set(richest_ids)
    remaining_ids = sorted(
        source_id for source_id in (int(index) for index in df.index)
        if source_id not in richest_set
    )
    ordered_source_ids = richest_ids + remaining_ids
    new_id_by_source_id = {
        source_id: new_id
        for new_id, source_id in enumerate(ordered_source_ids, start=1)
    }

    # Selecting a list of column labels always yields a DataFrame; cast past
    # the same __getitem__ stub imprecision as above.
    selected = cast(
        "pd.DataFrame", df.loc[ordered_source_ids, ["first_name", "last_name"]],
    ).copy()
    selected["customer_id"] = [
        new_id_by_source_id[source_id] for source_id in selected.index
    ]
    selected = selected.loc[:, CUSTOMERS_COLUMNS].reset_index(drop=True)
    return selected, new_id_by_source_id


def _select_richest_customer_ids(
    df_accepted_bookings: pd.DataFrame,
    count: int,
) -> list[int]:
    """Pick the source `customer_id`s with the most accepted pre-existing bookings.

    Ties are broken by ascending `customer_id`, so the result is reproducible
    across runs against the same source data.

    Args:
        df_accepted_bookings: Accepted bookings (see
            `prepare_accepted_bookings`), still keyed by the source pickle's
            `customer_id`.
        count: Number of customer ids to select.

    Returns:
        list[int]: Up to `count` source customer ids, sorted ascending.

    """
    booking_counts = (
        df_accepted_bookings.groupby("customer_id")
        .size()
        .to_frame("booking_count")
        .reset_index()
        .sort_values(["booking_count", "customer_id"], ascending=[False, True])
    )
    selected = booking_counts["customer_id"].head(count).astype(int).tolist()
    return sorted(selected)


def remap_bookings_to_new_customer_ids(
    df_accepted_bookings: pd.DataFrame,
    new_customer_id_by_source_id: dict[int, int],
) -> pd.DataFrame:
    """Replace each booking's source `customer_id` with its loaded, remapped id.

    `prepare_customers_dataframe` loads every customer, so every source
    `customer_id` must have an entry in `new_customer_id_by_source_id`. A
    dropped booking would make `reconcile_room_availability_status` flip its
    nights back to `Available`, so a gap fails the load instead.

    Args:
        df_accepted_bookings: Accepted bookings (see
            `prepare_accepted_bookings`), still keyed by the source pickle's
            `customer_id`.
        new_customer_id_by_source_id: ``{source customer_id: new customer_id}``
            remap from `prepare_customers_dataframe`, covering every loaded
            customer.

    Returns:
        pd.DataFrame: `df_accepted_bookings` with `customer_id` replaced by
        the new id.

    Raises:
        ValueError: If any booking's customer has no entry in the remap
            (e.g. `customers.pkl` and `room_bookings.pkl` out of sync).

    """
    unmapped = df_accepted_bookings.loc[
        ~df_accepted_bookings["customer_id"].isin(new_customer_id_by_source_id),
        "customer_id",
    ]
    if not unmapped.empty:
        msg = (
            f"{len(unmapped)} accepted pre-existing bookings reference a "
            "customer_id with no entry in customers.pkl, e.g. "
            f"{sorted(unmapped.unique().tolist())[:5]}."
        )
        raise ValueError(msg)
    df_bookings = df_accepted_bookings.copy()
    df_bookings["customer_id"] = (
        cast("pd.Series", df_bookings["customer_id"])
        .map(new_customer_id_by_source_id)
        .astype(int)
    )
    return df_bookings.reset_index(drop=True)
