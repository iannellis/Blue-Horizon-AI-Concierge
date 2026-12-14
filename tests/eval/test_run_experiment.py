"""Tests for eval/experiment/runner.py and local_runner.py helper functions."""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from eval.experiment.config import load_eval_config
from eval.experiment.local_runner import _score_example_locally
from eval.experiment.runner import _parse_args

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run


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
    assert args.config == "eval/experiment/eval_config.toml"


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
    cfg = load_eval_config("eval/experiment/eval_config.toml", dataset)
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
