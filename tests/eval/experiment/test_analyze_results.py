"""Tests for `analyze_results`, the problem-case detection rules."""

from __future__ import annotations

import pytest

from eval.experiment import analyze_results


def _score(value: object) -> dict[str, object]:
    """Wrap a score in the persisted feedback shape.

    Args:
        value: Score to wrap.

    Returns:
        dict[str, object]: Feedback payload.

    """
    return {"score": value}


class TestDetectProblems:
    """Each of the three criteria triggers independently."""

    def test_clean_case_has_no_problems(self) -> None:
        """Passing scores at the thresholds raise nothing."""
        metrics = {
            "info_reference_subset_pass_rate": _score(1.0),
            "judge_consumer_quality": _score(4.0),
            "judge_grounding_faithfulness": _score(1.0),
        }

        assert analyze_results.detect_problems(metrics) == []

    def test_info_pass_rate_below_one_carries_failures(self) -> None:
        """A sub-1.0 pass rate is flagged with its parsed failure records."""
        failures = '[{"turn_index": 1, "missing_snippets": ["x"]}]'
        metrics = {
            "info_reference_subset_pass_rate": _score(0.5),
            "info_reference_subset_turns": _score(2),
            "info_reference_subset_failures": {"value": failures},
        }

        (name, rate, turns, records), = analyze_results.detect_problems(metrics)

        assert (name, rate, turns) == ("info_reference_subset_pass", 0.5, 2)
        assert records == [{"turn_index": 1, "missing_snippets": ["x"]}]

    def test_skipped_info_metric_is_not_flagged(self) -> None:
        """A skipped info metric is ignored even with a low pass rate."""
        metrics = {
            "info_reference_subset_pass_rate": _score(0.0),
            "info_reference_subset_skipped": _score(1.0),
        }

        assert analyze_results.detect_problems(metrics) == []

    def test_judge_quality_below_four_is_flagged(self) -> None:
        """Quality under 4.0 is flagged; exactly 4.0 is not."""
        low = {"judge_consumer_quality": _score(3.9)}

        assert analyze_results.detect_problems(low) == [
            ("judge_consumer_quality", 3.9, None, None),
        ]

    def test_zero_faithfulness_is_flagged_but_missing_is_not(self) -> None:
        """Only an explicit 0.0 faithfulness is flagged."""
        zero = {"judge_grounding_faithfulness": _score(0.0)}
        absent = {"judge_grounding_faithfulness": {"score": None}}

        assert analyze_results.detect_problems(zero) == [
            ("judge_grounding_faithfulness", 0.0, None, None),
        ]
        assert analyze_results.detect_problems(absent) == []


class TestFmt:
    """`fmt` formats numbers and passes anything else through."""

    @pytest.mark.parametrize(
        ("value", "expected"),
        [(None, "None"), (0.5, "0.5000"), ("2", "2.0000"), ("n/a", "n/a")],
    )
    def test_formats(self, value: object, expected: str) -> None:
        """None, numbers, numeric strings and junk each format as documented.

        Args:
            value: Input to format.
            expected: Expected output.

        """
        assert analyze_results.fmt(value) == expected


def test_render_case_reports_missing_snippets() -> None:
    """The rendered report names the turn and its missing snippet count."""
    metrics = {
        "info_reference_subset_pass_rate": _score(0.5),
        "info_reference_subset_turns": _score(2),
        "info_reference_subset_failures": {
            "value": [
                {
                    "turn_index": 1,
                    "missing_snippets": ["pool"],
                    "expected_snippets": ["pool", "gym"],
                },
            ],
        },
    }
    problems = analyze_results.detect_problems(metrics)
    record = analyze_results.build_case_record("case_1", metrics, problems)

    text = "\n".join(analyze_results.render_case(record))

    assert "CASE: case_1" in text
    assert "Turn 1: 1/2 snippets missing" in text
    assert 'MISSING: "pool"' in text
