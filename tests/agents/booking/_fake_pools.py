"""Fake async connection pools shared by the booking unavailability tests."""

from unittest.mock import AsyncMock, MagicMock


def failing_connection_cm(exc: BaseException) -> MagicMock:
    """Build a connection context manager whose `__aenter__` raises.

    Args:
        exc: The exception raised on entry.

    Returns:
        A mock usable as the return value of `pool.connection(...)`.

    """
    connection_cm = MagicMock()
    connection_cm.__aenter__ = AsyncMock(side_effect=exc)
    connection_cm.__aexit__ = AsyncMock(return_value=False)
    return connection_cm


def empty_result_connection_cm() -> MagicMock:
    """Build a connection context manager whose queries return no rows.

    Returns:
        A mock usable as the return value of `pool.connection(...)`.

    """
    cursor = MagicMock()
    cursor.__aenter__ = AsyncMock(return_value=cursor)
    cursor.__aexit__ = AsyncMock(return_value=False)
    cursor.execute = AsyncMock()
    cursor.fetchall = AsyncMock(return_value=[])
    cursor.fetchone = AsyncMock(return_value=None)

    transaction_cm = MagicMock()
    transaction_cm.__aenter__ = AsyncMock(return_value=None)
    transaction_cm.__aexit__ = AsyncMock(return_value=False)

    conn = MagicMock()
    conn.__aenter__ = AsyncMock(return_value=conn)
    conn.__aexit__ = AsyncMock(return_value=False)
    conn.execute = AsyncMock()
    conn.transaction = MagicMock(return_value=transaction_cm)
    conn.cursor = MagicMock(return_value=cursor)

    connection_cm = MagicMock()
    connection_cm.__aenter__ = AsyncMock(return_value=conn)
    connection_cm.__aexit__ = AsyncMock(return_value=False)
    return connection_cm


def pool_returning(connection_cm: MagicMock) -> MagicMock:
    """Build a fake pool whose `.connection(...)` returns the given manager.

    Args:
        connection_cm: The context manager every checkout returns.

    Returns:
        A mock pool.

    """
    pool = MagicMock()
    pool.connection = MagicMock(return_value=connection_cm)
    return pool
