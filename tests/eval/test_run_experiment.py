"""Tests for eval/run_experiment.py helper functions."""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
import os
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from eval.config import load_eval_config
from eval.eval_db import use_eval_database
from eval.run_experiment import (
    _parse_args,
    _score_example_locally,
)

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.config import EvalConfig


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


def test_defaults_run_smoke_dataset_with_packaged_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """With no flags the CLI evaluates the smoke dataset using eval_config.toml.

    Args:
        monkeypatch: Pytest fixture replacing ``sys.argv``.

    """
    monkeypatch.setattr(sys, "argv", ["run_experiment"])
    args = _parse_args()
    assert args.dataset == "smoke"
    assert args.config == "eval/eval_config.toml"


def test_unknown_dataset_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    """--dataset accepts only ``smoke`` or ``full``.

    Args:
        monkeypatch: Pytest fixture replacing ``sys.argv``.

    """
    monkeypatch.setattr(sys, "argv", ["run_experiment", "--dataset", "tiny"])
    with pytest.raises(SystemExit):
        _parse_args()


@pytest.mark.parametrize("dataset", ["smoke", "full"])
def test_dataset_role_sets_experiment_names(dataset: str) -> None:
    """The dataset role fills in the dataset name, prefix and notes.

    Args:
        dataset: Dataset role passed to ``load_eval_config``.

    """
    cfg = load_eval_config("eval/eval_config.toml", dataset)
    assert cfg.experiment.dataset_name == f"BlueHorizonEval_{dataset}"
    assert cfg.experiment.experiment_prefix == f"hotel-agent-eval-{dataset}"
    assert cfg.experiment.run_notes == f"{dataset.capitalize()} dataset"


class TestScoreExampleLocally:
    """_score_example_locally() keeps scoring when one evaluator raises."""

    def test_failed_evaluator_is_skipped_and_others_still_score(self) -> None:
        """A raising evaluator adds no feedback; the rest are still collected."""

        def _failing(_run: object, _example: object) -> list[dict[str, object]]:
            msg = "judge returned text instead of a function call"
            raise RuntimeError(msg)

        async def _passing(_run: object, _example: object) -> list[dict[str, object]]:
            return [{"key": "route_accuracy", "score": 1.0}]

        run = cast("Run", SimpleNamespace(outputs={}))
        example = cast("Example", SimpleNamespace(id="example-1", inputs={}))

        feedback = asyncio.run(
            _score_example_locally(run, example, [_failing, _passing]),
        )

        assert feedback == [{"key": "route_accuracy", "score": 1.0}]
