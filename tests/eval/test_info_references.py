"""Tests for eval/evaluators/_info_references.py.

Covers pure helpers (_normalize_text, split_reference_snippets,
_build_reference_candidate_text, _reference_subset_match) and the
end-to-end eval_info_reference_subset() function via minimal mock objects.
"""

# ruff: noqa: S101

from __future__ import annotations

from types import SimpleNamespace
from typing import TYPE_CHECKING, cast

import pytest

from eval.core.models import TurnOutput
from eval.evaluators._info_references import (
    _build_reference_candidate_text,
    _normalize_text,
    _reference_subset_match,
    eval_info_reference_subset,
    split_reference_snippets,
)
from tests.eval.conftest import make_example, make_run

if TYPE_CHECKING:
    from eval.experiment.config import EvalConfig

# ---------------------------------------------------------------------------
# Helpers for constructing minimal mock objects
# ---------------------------------------------------------------------------


def _make_cfg(
    *,
    json_value_max: int = 10_000,
    info_filter_failures_max: int = 50,
    reference_chars: int = 2_000,
) -> EvalConfig:
    """Build a minimal cfg-like object.

    Args:
        json_value_max: Maximum JSON string length.
        info_filter_failures_max: Maximum failure entries to keep.
        reference_chars: Maximum reference string length.

    Returns:
        EvalConfig: A `SimpleNamespace` with `evaluator_limits` and `ragas`
        attributes, cast to `EvalConfig` since `eval_info_reference_subset`
        only ever reads those attributes off it.

    """
    limits = SimpleNamespace(
        json_value_max=json_value_max,
        info_filter_failures_max=info_filter_failures_max,
    )
    ragas = SimpleNamespace(reference_chars=reference_chars)
    return cast("EvalConfig", SimpleNamespace(evaluator_limits=limits, ragas=ragas))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        pytest.param("", "", id="empty"),
        pytest.param("Hello WORLD", "hello world", id="lowercase"),
        pytest.param("a   b   c", "a b c", id="collapse-spaces"),
        pytest.param("  hello  ", "hello", id="strip"),
        pytest.param("a\nb\tc", "a b c", id="newline-tab"),
        pytest.param("spa hours 9am", "spa hours 9am", id="unchanged"),
    ],
)
def test_normalize_text(text: str, expected: str) -> None:
    """_normalize_text lowercases and collapses whitespace.

    Args:
        text: Input text.
        expected: Expected normalised text.

    """
    assert _normalize_text(text) == expected


@pytest.mark.parametrize(
    ("reference", "expected"),
    [
        pytest.param("", [], id="empty"),
        pytest.param("pool open 9am", ["pool open 9am"], id="single"),
        pytest.param("a | b | c", ["a", "b", "c"], id="three"),
        pytest.param("  | valid snippet |   ", ["valid snippet"], id="blank-parts"),
        pytest.param("  first  |  second  ", ["first", "second"], id="stripped"),
    ],
)
def test_split_reference_snippets(reference: str, expected: list[str]) -> None:
    """split_reference_snippets splits on ' | ' and drops blank parts.

    Args:
        reference: Raw reference string.
        expected: Expected snippets.

    """
    assert split_reference_snippets(reference) == expected


# ---------------------------------------------------------------------------
# _build_reference_candidate_text
# ---------------------------------------------------------------------------


class TestBuildReferenceCandidateText:
    """_build_reference_candidate_text assembles context + assistant text."""

    def test_no_contexts_no_assistant_returns_empty(self) -> None:
        """A turn with neither contexts nor assistant text returns ''."""
        assert _build_reference_candidate_text(TurnOutput()) == ""

    def test_assistant_text_only(self) -> None:
        """Only assistant_text → that text is returned directly."""
        turn = TurnOutput(assistant_text="The pool closes at 10pm.")
        assert _build_reference_candidate_text(turn) == "The pool closes at 10pm."

    def test_contexts_only(self) -> None:
        """Only contexts_used → joined context string is returned."""
        turn = TurnOutput(contexts_used=["context A", "context B"])
        result = _build_reference_candidate_text(turn)
        assert "context A" in result
        assert "context B" in result

    def test_both_contexts_and_assistant(self) -> None:
        """Both contexts and assistant_text are combined."""
        turn = TurnOutput(
            contexts_used=["relevant context"],
            assistant_text="Direct answer.",
        )
        result = _build_reference_candidate_text(turn)
        assert "relevant context" in result
        assert "Direct answer." in result



# ---------------------------------------------------------------------------
# _reference_subset_match
# ---------------------------------------------------------------------------


class TestReferenceSubsetMatch:
    """_reference_subset_match checks whether all snippets appear in candidate."""

    def test_all_snippets_present_returns_true(self) -> None:
        """When every snippet is found, matched=True and missing is empty."""
        matched, missing = _reference_subset_match(
            ["pool open 9am", "spa requires booking"],
            "The pool open 9am daily. The spa requires booking in advance.",
        )
        assert matched is True
        assert missing == []

    def test_missing_snippet_returns_false(self) -> None:
        """A snippet absent from the candidate produces matched=False."""
        matched, missing = _reference_subset_match(
            ["pool open 9am", "gym free weights"],
            "The pool open 9am daily.",
        )
        assert matched is False
        assert "gym free weights" in missing

    def test_empty_snippets_list_returns_true(self) -> None:
        """With no snippets to check, the result is trivially True."""
        matched, missing = _reference_subset_match([], "some text")
        assert matched is True
        assert missing == []

    def test_multiple_missing_snippets_all_reported(self) -> None:
        """All missing snippets are listed, not just the first."""
        matched, missing = _reference_subset_match(
            ["a", "b", "c"],
            "only a is here",
        )
        assert matched is False
        assert "b" in missing
        assert "c" in missing


# ---------------------------------------------------------------------------
# eval_info_reference_subset (end-to-end with mocks)
# ---------------------------------------------------------------------------


class TestEvalInfoReferenceSubset:
    """eval_info_reference_subset() returns correct LangSmith feedback dicts."""

    def test_no_reference_turns_returns_skipped(self) -> None:
        """Turns with no reference field produce the 'skipped' result."""
        run = make_run([{"contexts_used": ["some context"], "assistant_text": "ok"}])
        example = make_example([{"user": "What is the wifi?"}])
        cfg = _make_cfg()
        results = eval_info_reference_subset(run, example, cfg=cfg)
        keys = [r["key"] for r in results]
        assert "info_reference_subset_skipped" in keys

    def test_all_snippets_found_pass_rate_one(self) -> None:
        """All snippets present → pass_rate=1.0."""
        snippet = "pool open 9am"
        run = make_run([{
            "contexts_used": [f"The {snippet} daily."],
            "assistant_text": "yes",
        }])
        example = make_example([{"user": "pool hours?", "reference": snippet}])
        cfg = _make_cfg()
        results = eval_info_reference_subset(run, example, cfg=cfg)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_pass_rate") == 1.0

    def test_snippet_missing_pass_rate_zero(self) -> None:
        """A snippet not found in contexts or response → pass_rate=0.0."""
        run = make_run([{
            "contexts_used": ["unrelated context"],
            "assistant_text": "I don't know.",
        }])
        example = make_example([{
            "user": "gym hours?",
            "reference": "gym open 6am to midnight",
        }])
        cfg = _make_cfg()
        results = eval_info_reference_subset(run, example, cfg=cfg)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_pass_rate") == 0.0

    def test_partial_pass_rate(self) -> None:
        """One passing and one failing turn produces a 0.5 pass rate."""
        snippet_found = "pool open 9am"
        snippet_missing = "gym open 6am"
        run = make_run([
            {"contexts_used": [f"The {snippet_found}."], "assistant_text": "yes"},
            {"contexts_used": ["unrelated"], "assistant_text": "no"},
        ])
        example = make_example([
            {"user": "pool?", "reference": snippet_found},
            {"user": "gym?", "reference": snippet_missing},
        ])
        cfg = _make_cfg()
        results = eval_info_reference_subset(run, example, cfg=cfg)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_pass_rate") == 0.5  # noqa: PLR2004

    def test_pipe_separated_reference_all_must_match(self) -> None:
        """All ' | '-separated snippets must be present to pass."""
        run = make_run([{
            "contexts_used": ["pool open 9am daily"],
            "assistant_text": "yes",
        }])
        example = make_example([{
            "user": "pool and spa?",
            "reference": "pool open 9am | spa requires booking",
        }])
        cfg = _make_cfg()
        results = eval_info_reference_subset(run, example, cfg=cfg)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_pass_rate") == 0.0

    def test_scored_turns_count(self) -> None:
        """info_reference_subset_turns reflects the number of scored turns."""
        snippet = "wifi free"
        run = make_run([
            {"contexts_used": [snippet], "assistant_text": "yes"},
            {"contexts_used": [snippet], "assistant_text": "yes"},
        ])
        example = make_example([
            {"user": "wifi?", "reference": snippet},
            {"user": "wifi again?", "reference": snippet},
        ])
        cfg = _make_cfg()
        results = eval_info_reference_subset(run, example, cfg=cfg)
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_turns") == 2.0  # noqa: PLR2004

    def test_reference_in_reply_ignores_contexts(self) -> None:
        """A reply-only turn fails when a snippet is only in the contexts."""
        run = make_run([{
            "contexts_used": ["Name: Kids Club\n[Metadata: category: Childcare]"],
            "assistant_text": "We offer Spa Services.",
        }])
        example = make_example([{
            "user": "What do you offer?",
            "reference": "Spa Services | Childcare",
            "reference_in_reply": True,
        }])
        results = eval_info_reference_subset(run, example, cfg=_make_cfg())
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_pass_rate") == 0.0

    def test_reference_in_reply_passes_when_reply_has_every_snippet(self) -> None:
        """A reply-only turn passes when the reply names every snippet."""
        run = make_run([{
            "contexts_used": [],
            "assistant_text": "We offer Spa Services and Childcare.",
        }])
        example = make_example([{
            "user": "What do you offer?",
            "reference": "Spa Services | Childcare",
            "reference_in_reply": True,
        }])
        results = eval_info_reference_subset(run, example, cfg=_make_cfg())
        scores = {r["key"]: r.get("score") for r in results}
        assert scores.get("info_reference_subset_pass_rate") == 1.0
