"""Tests for `dataset`, case-file validation and argument parsing."""

# ruff: noqa: SLF001, PLR2004

from __future__ import annotations

import argparse
import json
from typing import TYPE_CHECKING

import pytest

from eval.experiment import dataset

if TYPE_CHECKING:
    from pathlib import Path


def _case(case_id: str, route: str = "info") -> dict[str, object]:
    """Build a minimal valid case.

    Args:
        case_id: Identifier for the case.
        route: Expected route for its single turn.

    Returns:
        dict[str, object]: Case payload.

    """
    return {"case_id": case_id, "turns": [{"user": "hi", "expected_route": route}]}


def _write(path: Path, lines: list[str]) -> Path:
    """Write lines to a JSONL file.

    Args:
        path: Destination file.
        lines: Raw lines to write.

    Returns:
        Path: The written file.

    """
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


class TestLoadCases:
    """`load_cases` fails loudly, with a line number, on bad input."""

    def test_loads_valid_cases_and_skips_blank_lines(self, tmp_path: Path) -> None:
        """Blank lines are ignored and extra keys are preserved."""
        extra = {**_case("b", "booking+info"), "note": "kept"}
        path = _write(
            tmp_path / "c.jsonl",
            [json.dumps(_case("a")), "", json.dumps(extra)],
        )

        cases = dataset.load_cases(path)

        assert [c.case_id for c in cases] == ["a", "b"]
        assert cases[1].model_dump()["note"] == "kept"

    def test_duplicate_case_id_is_reported_with_line(self, tmp_path: Path) -> None:
        """A repeated case_id names the offending line."""
        line = json.dumps(_case("a"))
        path = _write(tmp_path / "c.jsonl", [line, line])

        with pytest.raises(ValueError, match=r"Line 2: duplicate case_id 'a'"):
            dataset.load_cases(path)

    def test_invalid_route_is_reported_with_field_location(
        self, tmp_path: Path,
    ) -> None:
        """A bad route names the line and the field path."""
        path = _write(tmp_path / "c.jsonl", [json.dumps(_case("a", "weather"))])

        with pytest.raises(ValueError, match=r"Line 1: turns\.0\.expected_route"):
            dataset.load_cases(path)

    def test_invalid_json_is_reported(self, tmp_path: Path) -> None:
        """Malformed JSON names the line."""
        path = _write(tmp_path / "c.jsonl", ["{nope"])

        with pytest.raises(ValueError, match=r"Line 1: invalid JSON"):
            dataset.load_cases(path)

    def test_empty_file_and_missing_file_are_rejected(self, tmp_path: Path) -> None:
        """No examples, or no file, is an error rather than an empty dataset."""
        with pytest.raises(ValueError, match="no examples"):
            dataset.load_cases(_write(tmp_path / "e.jsonl", ["", "  "]))
        with pytest.raises(ValueError, match="not found"):
            dataset.load_cases(tmp_path / "missing.jsonl")


class TestPositiveInt:
    """`_positive_int` accepts only integers greater than zero."""

    def test_accepts_positive(self) -> None:
        """A positive integer string parses."""
        assert dataset._positive_int("50") == 50

    @pytest.mark.parametrize("text", ["0", "-3", "abc", "1.5"])
    def test_rejects_non_positive_or_non_integer(self, text: str) -> None:
        """Zero, negatives, and non-integers raise an argparse error.

        Args:
            text: Candidate argument text.

        """
        with pytest.raises(argparse.ArgumentTypeError):
            dataset._positive_int(text)
