"""Fixtures shared by the booking tests that need a real database."""

from __future__ import annotations

import os

import pytest


@pytest.fixture
def rw_db_url() -> str:
    """Return `PGSQL_RW_DB_URL`; `tests/conftest.py` skips the test when unset.

    Returns:
        The read-write (`bh_agent_rw`) database URL.

    """
    return os.environ["PGSQL_RW_DB_URL"]
