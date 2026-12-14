"""Tests for `ci_check`, the baseline pass/fail decision."""

# ruff: noqa: SLF001

from __future__ import annotations

import json
from typing import TYPE_CHECKING, Any, ClassVar

from eval.experiment import ci_check

if TYPE_CHECKING:
    from pathlib import Path

    import pytest


class TestEvaluateMetric:
    """Strict metrics need every case at 1.0, soft ones a mean threshold."""

    def test_no_scores_fails(self) -> None:
        """A metric with no scores cannot pass, whatever its threshold."""
        assert ci_check._evaluate_metric(
            case_scores=[], min_allowed=0.0, strict=False,
        ) == (False, "N/A")

    def test_strict_fails_on_a_single_sub_one_score(self) -> None:
        """One failing case fails a strict metric even if the mean is high."""
        passed, text = ci_check._evaluate_metric(
            case_scores=[1.0] * 9 + [0.99], min_allowed=1.0, strict=True,
        )

        assert not passed
        assert text == "1fail"

    def test_strict_passes_when_all_cases_are_one(self) -> None:
        """All-ones passes a strict metric."""
        assert ci_check._evaluate_metric(
            case_scores=[1.0, 1.0], min_allowed=1.0, strict=True,
        ) == (True, "1.0000")

    def test_soft_threshold_is_inclusive(self) -> None:
        """A mean exactly at `min_allowed` passes."""
        passed, text = ci_check._evaluate_metric(
            case_scores=[0.5, 1.0], min_allowed=0.75, strict=False,
        )

        assert passed
        assert text == "0.7500"

    def test_soft_fails_below_threshold(self) -> None:
        """A mean under `min_allowed` fails."""
        passed, _ = ci_check._evaluate_metric(
            case_scores=[0.5, 0.9], min_allowed=0.75, strict=False,
        )

        assert not passed


class TestCollectScores:
    """Scores are gathered per metric, skipping non-numeric ones."""

    def test_skips_missing_boolean_and_nan_scores(self, tmp_path: Path) -> None:
        """Only finite numeric scores are collected."""
        rows = [
            {"evaluators": {"a": {"score": 1.0}, "b": {"score": None}}},
            {"evaluators": {"a": {"score": True}, "b": {"score": "0.5"}}},
            {"evaluators": {"a": {"score": float("nan")}}},
            {},
        ]
        path = tmp_path / "results.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in rows) + "\n\n")

        assert ci_check._collect_scores(path) == {"a": [1.0], "b": [0.5]}


class TestRunChecks:
    """The overall verdict fails on any failing or missing metric."""

    _BASELINE: ClassVar[dict[str, Any]] = {
        "metrics": {
            "strict_m": {"baseline": 1.0, "min_allowed": 1.0, "strict": True},
            "soft_m": {"baseline": 0.9, "min_allowed": 0.8, "strict": False},
        },
    }

    def test_all_passing(self, capsys: pytest.CaptureFixture[str]) -> None:
        """Every metric meeting its threshold passes the run.

        Args:
            capsys: Captures the printed report.

        """
        scores = {"strict_m": [1.0], "soft_m": [0.8, 0.9]}

        assert ci_check._run_checks(scores, self._BASELINE)
        assert "All checks passed." in capsys.readouterr().out

    def test_missing_baseline_metric_fails(self) -> None:
        """A baseline metric absent from the results fails the run."""
        assert not ci_check._run_checks({"strict_m": [1.0]}, self._BASELINE)

    def test_extra_result_metric_is_ignored(self) -> None:
        """A metric the baseline does not name never affects the verdict."""
        scores = {"strict_m": [1.0], "soft_m": [0.9], "other": [0.0]}

        assert ci_check._run_checks(scores, self._BASELINE)
