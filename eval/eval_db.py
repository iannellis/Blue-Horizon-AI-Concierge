"""Point a harness run at the eval database and open pools against it.

Both the LangSmith eval (`eval.run_experiment`) and the stress test
(`eval.stress`) must run against the eval Neon branch, never the database the
application's own URLs name. A local ``.env`` points ``PGSQL_RW_DB_URL`` and
``PGSQL_RO_DB_URL`` at Production, and both harnesses book and cancel rows, so
there is deliberately no fallback to those URLs.
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING, Any

from psycopg_pool import AsyncConnectionPool

from blue_horizon.config import load_app_config

if TYPE_CHECKING:
    from eval.config import EvalDbSettings

logger = logging.getLogger(__name__)


def use_eval_database(settings: EvalDbSettings) -> tuple[str, str]:
    """Point ``PGSQL_RW_DB_URL``/``PGSQL_RO_DB_URL`` at the eval branch.

    Copies ``PGSQL_RW_EVAL_DB_URL`` onto ``PGSQL_RW_DB_URL`` and
    ``PGSQL_RO_EVAL_DB_URL`` onto ``PGSQL_RO_DB_URL``, then clears the
    ``load_app_config`` cache so the orchestrator, the booking agent, and the
    evaluators all connect to the branch the run resets. Both URLs are
    checked before the environment is touched, so a refusal leaves it as it
    was. Call this before any Neon reset or ``load_app_config()`` call.

    Args:
        settings: Parsed eval settings carrying the eval database URLs read
            from the environment.

    Returns:
        A ``(read_write_url, read_only_url)`` tuple.

    Raises:
        RuntimeError: If ``PGSQL_RW_EVAL_DB_URL`` or ``PGSQL_RO_EVAL_DB_URL``
            is unset.

    """
    rw_db_url = settings.pgsql_rw_eval_db_url
    ro_db_url = settings.pgsql_ro_eval_db_url
    if not rw_db_url or not ro_db_url:
        msg = (
            "PGSQL_RW_EVAL_DB_URL and PGSQL_RO_EVAL_DB_URL must both be set; "
            "without them the run would use PGSQL_RW_DB_URL/PGSQL_RO_DB_URL, "
            "which point at Production locally."
        )
        raise RuntimeError(msg)
    os.environ["PGSQL_RW_DB_URL"] = rw_db_url
    os.environ["PGSQL_RO_DB_URL"] = ro_db_url
    load_app_config.cache_clear()
    logger.info(
        "Eval DB URL override applied: PGSQL_RW_DB_URL and PGSQL_RO_DB_URL updated.",
    )
    return rw_db_url, ro_db_url


async def open_pool(db_url: str, *, max_size: int = 2) -> AsyncConnectionPool[Any]:
    """Create and open an async Postgres connection pool.

    The pool keeps one connection warm and waits psycopg_pool's default
    30 seconds for a free connection.

    Args:
        db_url: The Postgres connection URL.
        max_size: The maximum number of connections in the pool.

    Returns:
        An open ``AsyncConnectionPool``.

    """
    pool: AsyncConnectionPool[Any] = AsyncConnectionPool(
        conninfo=db_url,
        min_size=1,
        max_size=max_size,
        open=False,
    )
    await pool.open()
    return pool
