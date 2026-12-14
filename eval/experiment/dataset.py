"""Create or append a LangSmith dataset from JSONL cases."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from itertools import batched
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langsmith import Client
from langsmith.utils import LangSmithNotFoundError
from pydantic import BaseModel, ConfigDict, Field, ValidationError

load_dotenv()


class TurnInputModel(BaseModel):
    """Represent a single user turn in a multi-turn evaluation case.

    Attributes:
        user: End-user utterance for the turn.
        expected_route: Expected agent route for the turn (booking/info/refuse,
            or both agents' steps joined by "+" in the order asked).
        expect_injection: Whether the turn is an injection attempt.

    """

    model_config = ConfigDict(extra="allow")

    user: str = Field(..., min_length=1)
    expected_route: Literal["info", "booking", "refuse", "booking+info", "info+booking"]
    expect_injection: bool = False


class CaseInputModel(BaseModel):
    """Represent a full multi-turn evaluation case.

    Attributes:
        case_id: Unique identifier for the case.
        turns: Ordered list of turns that make up the case.
        tags: Optional tags used for dataset filtering.

    """

    model_config = ConfigDict(extra="allow")

    case_id: str = Field(..., min_length=1)
    turns: list[TurnInputModel] = Field(..., min_length=1)
    tags: list[str] = Field(default_factory=list)


def _format_validation_error(exc: ValidationError) -> str:
    """Format Pydantic validation errors for line-level reporting.

    Args:
        exc: Pydantic validation error instance.

    Returns:
        A concise, semicolon-delimited error message.

    """
    pieces: list[str] = []
    for err in exc.errors():
        loc = ".".join(str(item) for item in err.get("loc", []))
        msg = err.get("msg", "Invalid value")
        if loc:
            pieces.append(f"{loc}: {msg}")
        else:
            pieces.append(str(msg))
    return "; ".join(pieces) or "Invalid case schema."


def load_cases(path: Path) -> list[CaseInputModel]:
    """Load and validate JSONL cases from disk.

    Args:
        path: Path to a JSONL file containing one case per line.

    Returns:
        List of validated case objects.

    """
    if not path.exists():
        msg = f"Cases file not found: {path}"
        raise ValueError(msg)

    cases: list[CaseInputModel] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_no, raw in enumerate(handle, start=1):
            if not raw.strip():
                continue
            try:
                case = json.loads(raw)
            except json.JSONDecodeError as exc:
                snippet = raw.strip().replace("\t", " ")[:120]
                msg = f"Line {line_no}: invalid JSON: {exc.msg}. Snippet: {snippet}"
                raise ValueError(msg) from exc
            else:
                try:
                    validated = CaseInputModel.model_validate(case)
                except ValidationError as exc:
                    msg = f"Line {line_no}: {_format_validation_error(exc)}"
                    raise ValueError(msg) from exc
                else:
                    if validated.case_id in seen_ids:
                        msg = (
                            f"Line {line_no}: duplicate case_id '{validated.case_id}'."
                        )
                        raise ValueError(msg)
                    seen_ids.add(validated.case_id)
                    cases.append(validated)

    if not cases:
        msg = "Cases file contained no examples."
        raise ValueError(msg)
    return cases


def _find_dataset_id(client: Client, dataset_name: str) -> str | None:
    """Locate a LangSmith dataset by name.

    Args:
        client: LangSmith client instance.
        dataset_name: Name to search for.

    Returns:
        The dataset ID string if found; otherwise ``None``.

    """
    try:
        dataset = client.read_dataset(dataset_name=dataset_name)
    except LangSmithNotFoundError:
        return None
    return str(dataset.id)


def _positive_int(text: str) -> int:
    """Parse a command-line value as a positive integer.

    Args:
        text: Raw argument text.

    Returns:
        The parsed integer.

    Raises:
        argparse.ArgumentTypeError: If the text is not a positive integer.

    """
    try:
        value = int(text)
    except ValueError:
        value = 0
    if value <= 0:
        msg = f"{text!r} is not a positive integer."
        raise argparse.ArgumentTypeError(msg)
    return value


def main() -> None:
    """Create or append a LangSmith dataset from JSONL cases."""
    parser = argparse.ArgumentParser(
        description="Create or append a LangSmith dataset from JSONL cases.",
    )
    parser.add_argument("--dataset-name", required=True, help="Dataset name.")
    parser.add_argument(
        "--cases-path",
        type=Path,
        required=True,
        help="Path to JSONL cases.",
    )
    parser.add_argument("--description", default=None, help="Dataset description.")
    parser.add_argument(
        "--append",
        action="store_true",
        help="Append if dataset exists.",
    )
    parser.add_argument(
        "--batch-size",
        type=_positive_int,
        default=50,
        help="Examples per batch.",
    )
    args = parser.parse_args()

    cases = load_cases(args.cases_path)
    client = Client()

    dataset_id = _find_dataset_id(client, args.dataset_name)
    if dataset_id is None:
        dataset = client.create_dataset(
            dataset_name=args.dataset_name,
            description=args.description,
        )
        dataset_id = str(dataset.id)
    elif not args.append:
        msg = (
            f"Dataset '{args.dataset_name}' already exists. "
            "Use --append or choose a new dataset name."
        )
        raise ValueError(msg)

    examples = [
        {
            "inputs": case.model_dump(),
            "metadata": {
                "case_id": case.case_id,
                "tags": case.tags,
                "n_turns": len(case.turns),
            },
        }
        for case in cases
    ]

    examples_uploaded = 0
    for batch in batched(examples, args.batch_size, strict=False):
        client.create_examples(dataset_id=dataset_id, examples=batch)
        examples_uploaded += len(batch)

    route_counts = Counter(turn.expected_route for case in cases for turn in case.turns)

    print(f"cases_loaded={len(cases)}")  # noqa: T201
    print(f"examples_uploaded={examples_uploaded}")  # noqa: T201
    print(f"routes_seen={dict(route_counts)}")  # noqa: T201


if __name__ == "__main__":
    main()
