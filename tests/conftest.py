"""Shared pytest configuration for the whole test suite.

Protects the Production Neon branch from `db_integration`-marked tests run
locally. Those tests (`tests/booking/test_write_ops.py`,
`tests/api/test_app.py`) read `PGSQL_RW_DB_URL`/`PGSQL_RO_DB_URL` directly,
which is also what the running app uses -- so on a developer machine, where
`.env` points those at the `Production` branch, a local `pytest -m
db_integration` silently books and cancels real rows there. `PGSQL_ROOT_DB_URL`
(read only by `tests/booking/test_db_invariants.py`'s `root_db_url` fixture,
for the one test that needs DDL privilege) carries the same risk if it were
ever pointed at Production directly -- see `blue_horizon/config.py`'s
`pgsql_root_parent_db_url`, which is deliberately a *different* variable
reserved for the Parent branch, precisely so it can never collide with this
one.

`pytest_configure` copies `PGSQL_RW_EVAL_DB_URL`/`PGSQL_RO_EVAL_DB_URL`/
`PGSQL_ROOT_EVAL_DB_URL` onto their plain-named counterparts before any test
reads them, so `db_integration` tests land on the `Development` branch. The
`db-integration-tests` job in `.github/workflows/ci.yml` sets the same three
`_EVAL` variables, so CI and a developer machine take one path.
`pytest_collection_modifyitems` skips every `db_integration` test unless all
three are set: copying only some of them would split one run across two
branches, and copying none would leave `.env`'s Production URLs in place.

It must call `load_dotenv()` itself, first, rather than relying on the
environment already having these variables when pytest starts. Without that
call, nothing in a plain local `pytest` invocation ever reads `.env` before
this hook runs -- `pytest_configure` fires before test collection, so it
sees whatever was already exported in the shell and nothing more, finds
every `_EVAL` variable unset, and overrides nothing. The variables that were
actually missing were only ever populated later and by accident, by whichever
`db_integration` test happened to import a module with its own module-level
`load_dotenv()` call first (e.g. `tests/api/test_app.py` importing
`blue_horizon.api.app`) -- and `load_dotenv()`'s default behaviour is to fill
in only variables that are still unset, so at that point it wrote `.env`'s
literal `PGSQL_RW_DB_URL`/`PGSQL_RO_DB_URL` (Production) straight into
`os.environ`, with this hook's override already having had its one chance
and missed it. `PGSQL_ROOT_DB_URL` has no literal entry in `.env` at all --
only this hook's derivation from `PGSQL_ROOT_EVAL_DB_URL` can ever set it --
so that failure mode was silent for the read/write variables and only
visibly broke (as a permanent skip) for the root one. Calling `load_dotenv()`
here first closes that window: this hook now always sees `.env`'s contents
before deciding whether to override them.

It also blanks `AXIOM_API_KEY`, so a test that runs the app's real `lifespan`
never ships its log lines to the Axiom dataset a developer's `.env` names.
Blanking rather than removing matters: `AppConfig` reads `.env` itself, and
only a variable present in the environment takes precedence over it.
"""

from __future__ import annotations

import os

import pytest
from dotenv import load_dotenv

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
