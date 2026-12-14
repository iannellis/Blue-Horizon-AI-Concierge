"""Tests for the eval database URL overrides in `eval.core.config`.

No database connection is required: only environment parsing is exercised.
"""

# ruff: noqa: S101

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest
from pydantic import ValidationError

from eval.core.config import EvalDbSettings
from eval.core.db import use_eval_database

if TYPE_CHECKING:
    from eval.experiment.config import EvalConfig

_OVERRIDE_VARS = ("PGSQL_RW_EVAL_DB_URL", "PGSQL_RO_EVAL_DB_URL")


class TestEvalDbOverrides:
    """A blank override is an error, not the same as an unset one.

    Callers combine an override with ``override or app_default``, so a blank
    value accepted here would silently fall back to the application URL,
    which in a local ``.env`` points at Production.
    """

    @pytest.mark.parametrize("env_var", _OVERRIDE_VARS)
    def test_blank_override_is_rejected(
        self, monkeypatch: pytest.MonkeyPatch, env_var: str,
    ) -> None:
        """Setting an override to an empty string fails validation."""
        monkeypatch.setenv(env_var, "")
        with pytest.raises(ValidationError):
            EvalDbSettings(_env_file=None)  # pyright: ignore[reportCallIssue]

    def test_unset_overrides_stay_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With neither variable set, both overrides are ``None``."""
        for env_var in _OVERRIDE_VARS:
            monkeypatch.delenv(env_var, raising=False)
        settings = EvalDbSettings(_env_file=None)  # pyright: ignore[reportCallIssue]
        assert settings.pgsql_rw_eval_db_url is None
        assert settings.pgsql_ro_eval_db_url is None


def _db_cfg(rw: str | None, ro: str | None) -> EvalConfig:
    """Build a cfg-like object carrying only the eval DB URL overrides.

    Args:
        rw: Value for ``pgsql_rw_eval_db_url``.
        ro: Value for ``pgsql_ro_eval_db_url``.

    Returns:
        EvalConfig: A `SimpleNamespace` cast to `EvalConfig`.

    """
    return cast(
        "EvalConfig",
        SimpleNamespace(pgsql_rw_eval_db_url=rw, pgsql_ro_eval_db_url=ro),
    )


class TestEvalDbUrlsRequired:
    """A run never falls back to the app URLs, which point at Production locally."""

    @pytest.mark.parametrize(
        ("rw", "ro"),
        [(None, None), ("postgresql://rw", None), (None, "postgresql://ro")],
    )
    def test_override_raises_when_either_url_is_unset(
        self,
        monkeypatch: pytest.MonkeyPatch,
        rw: str | None,
        ro: str | None,
    ) -> None:
        """Either eval URL missing aborts before the env is touched.

        Args:
            monkeypatch: Pytest fixture isolating the environment.
            rw: Read-write eval URL, or None.
            ro: Read-only eval URL, or None.

        """
        monkeypatch.setenv("PGSQL_RW_DB_URL", "postgresql://production")
        with pytest.raises(RuntimeError, match="PGSQL_RO_EVAL_DB_URL"):
            use_eval_database(_db_cfg(rw, ro))
        assert os.environ["PGSQL_RW_DB_URL"] == "postgresql://production"

    def test_override_applies_both_urls(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """With both set, the app URLs are pointed at the eval branch.

        Args:
            monkeypatch: Pytest fixture isolating the environment.

        """
        monkeypatch.setenv("PGSQL_RW_DB_URL", "postgresql://production")
        monkeypatch.setenv("PGSQL_RO_DB_URL", "postgresql://production-ro")
        use_eval_database(_db_cfg("postgresql://rw", "postgresql://ro"))
        assert os.environ["PGSQL_RW_DB_URL"] == "postgresql://rw"
        assert os.environ["PGSQL_RO_DB_URL"] == "postgresql://ro"
