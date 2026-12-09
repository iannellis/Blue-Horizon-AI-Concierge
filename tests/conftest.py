"""Shared pytest configuration for the whole test suite.

Keeps `db_integration` tests off Production. A local `.env` points
`PGSQL_RW_DB_URL` and `PGSQL_RO_DB_URL` at Production, so `pytest_configure`
copies the three `_EVAL` suffixed URLs over the plain ones, and
`pytest_collection_modifyitems` skips every `db_integration` test unless all
three are set. Tests may therefore read the plain variables without their
own skip checks.

`load_dotenv()` runs first so the override sees `.env`; otherwise a later
module-level `load_dotenv()` would fill in the Production URLs after the
override had already run. `AXIOM_API_KEY` is blanked, not removed, because
only a variable present in the environment outranks `AppConfig`'s own read
of `.env`.
"""

from __future__ import annotations

import os
from typing import TYPE_CHECKING, cast
from unittest.mock import AsyncMock, create_autospec

import pytest
from dotenv import load_dotenv

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

_EVAL_URL_OVERRIDES = {
    "PGSQL_RW_DB_URL": "PGSQL_RW_EVAL_DB_URL",
    "PGSQL_RO_DB_URL": "PGSQL_RO_EVAL_DB_URL",
    "PGSQL_ROOT_DB_URL": "PGSQL_ROOT_EVAL_DB_URL",
}


def pytest_configure(config: object) -> None:  # noqa: ARG001
    """Point `db_integration` tests at the eval database, if configured.

    Args:
        config: The pytest `Config` object (unused; required by the
            `pytest_configure` hook signature).

    """
    # Must run before the override loop below, and before any test module
    # gets the chance to call load_dotenv() on its own -- see this module's
    # docstring for the failure mode that created.
    load_dotenv()

    for target_var, eval_var in _EVAL_URL_OVERRIDES.items():
        eval_url = os.environ.get(eval_var)
        if eval_url:
            os.environ[target_var] = eval_url

    os.environ["AXIOM_API_KEY"] = ""


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Skip `db_integration` tests unless every eval database URL is set.

    Args:
        items: Collected test items, modified in place.

    """
    missing = [var for var in _EVAL_URL_OVERRIDES.values() if not os.environ.get(var)]
    if not missing:
        return
    skip = pytest.mark.skip(
        reason=f"db_integration needs {', '.join(missing)}; not using .env's URLs",
    )
    for item in items:
        if "db_integration" in item.keywords:
            item.add_marker(skip)


@pytest.fixture
def mock_op(monkeypatch: pytest.MonkeyPatch) -> Callable[..., AsyncMock]:
    """Provide an installer of autospecced mocks over real async functions.

    Autospec keeps the real signature, so a call with a renamed or missing
    argument fails the test instead of passing silently.

    Args:
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        A function `(module, name, *, return_value=None, side_effect=None)`
        that replaces `module.name` with an autospecced mock and returns it.

    """

    def install(
        module: ModuleType,
        name: str,
        *,
        return_value: object = None,
        side_effect: object = None,
    ) -> AsyncMock:
        mock = create_autospec(
            getattr(module, name), return_value=return_value, side_effect=side_effect,
        )
        monkeypatch.setattr(module, name, mock)
        return cast("AsyncMock", mock)

    return install
