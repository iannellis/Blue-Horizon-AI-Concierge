"""Run LangSmith evaluations for the hotel agent dataset and persist artifacts."""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import logging
import os
import platform
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from functools import partial
from typing import TYPE_CHECKING, Any, cast

from dotenv import load_dotenv
from langsmith import Client
from langsmith.evaluation import aevaluate

from blue_horizon.config import load_app_config
from eval._result_utils import (
    build_error_summary,
    build_results_row,
    compute_latency_summary,
    format_latency_table,
    summarize_results,
)
from eval._utils import configure_run_logging, json_safe
from eval.booking_db_manager import reset_neon_branch
from eval.config import load_eval_config
from eval.evaluators import (
    eval_booking_expected_search,
    eval_booking_outcome_and_invariants,
    eval_info_expected_filters,
    eval_info_reference_subset,
    eval_injection_tripwires,
    eval_llm_rubrics,
    eval_moderation_flags,
    eval_rag_metrics_info_turns,
    eval_routing_accuracy,
    eval_turn_latency,
)
from eval.langsmith_target import run_example
from eval.run_metadata import build_metadata

if TYPE_CHECKING:
    from collections.abc import Iterable, MutableMapping
    from pathlib import Path

    from langsmith.schemas import Example, Run

    from eval.config import EvalConfig

load_dotenv()

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class RunArtifacts:
    """Stores filesystem paths for evaluation artifacts.

    Attributes:
        output_dir: Directory containing the artifact files for this run.
        results_path: JSONL file with per-example results and evaluator feedback.
        summary_path: JSON file with aggregate evaluation statistics.

    """

    output_dir: Path
    results_path: Path
    summary_path: Path


@dataclass(frozen=True)
class SummaryContext:
    """Stores experiment metadata for summary generation.

    Attributes:
        dataset_name: Name of the evaluated dataset.
        experiment_name: Name of the experiment run.
        max_concurrency: Max concurrency used during evaluation.
        started_at: Experiment start timestamp.
        finished_at: Experiment completion timestamp.
        upload_results: Whether LangSmith uploads were enabled.
        metadata: The same metadata attached to the LangSmith experiment
            (git commit, models, config fingerprints), mirrored into
            ``summary.json`` so it is available locally even when
            ``upload_results`` is ``False``.

    """

    dataset_name: str
    experiment_name: str
    max_concurrency: int
    started_at: datetime
    finished_at: datetime
    upload_results: bool
    metadata: Mapping[str, object]


def _build_experiment_name(
    prefix: str,
    run_notes: str | None,
    started_at: datetime,
) -> str:
    """Build the experiment name using the prefix, timestamp, and notes.

    Args:
        prefix: Base prefix for the experiment name.
        run_notes: Optional run notes to append.
        started_at: Timestamp for the experiment start.

    Returns:
        The formatted experiment name.

    """
    timestamp = _format_timestamp(started_at)
    name = f"{prefix}_{timestamp}"
    if run_notes:
        notes_token = _sanitize_notes(run_notes)
        if notes_token:
            name = f"{name}_{notes_token}"
    return name


def _format_timestamp(timestamp: datetime) -> str:
    """Format a timestamp for experiment naming.

    Args:
        timestamp: Timestamp to format.

    Returns:
        Timestamp string formatted as YYYYMMDD_HHMMSS.

    """
    return timestamp.strftime("%Y%m%d_%H%M%S")


def _sanitize_notes(notes: str) -> str:
    """Sanitize notes into a filesystem-friendly token.

    Args:
        notes: Raw run notes.

    Returns:
        Sanitized notes token with only letters, digits, and underscores.

    """
    replaced = notes.strip().replace(" ", "_")
    token = re.sub(r"[^A-Za-z0-9_]", "", replaced)
    return token[:40]


def _resolve_run_notes(
    configured_notes: str | None,
    case_ids: list[str] | None,
) -> str | None:
    """Replace the configured run notes with a subset label when case-filtered.

    The configured ``run_notes`` (e.g. "Full dataset") describes
    the full dataset and becomes misleading in the experiment name and output
    directory once ``--case-id`` restricts the run to a handful of examples.
    When a case-id filter is active, this builds a notes string derived from the
    requested case IDs instead, so downstream naming makes the subset explicit
    rather than claiming to be the full run.

    Args:
        configured_notes: The ``run_notes`` value from the TOML config.
        case_ids: Requested case_id filter, or ``None`` to run the full dataset.

    Returns:
        ``configured_notes`` unchanged when no case-id filter is active,
        otherwise a "subset_..." label built from ``case_ids``.

    """
    if case_ids is None:
        return configured_notes
    if len(case_ids) == 1:
        return f"subset_{case_ids[0]}"
    shown = "_".join(case_ids[:2])
    return f"subset_{len(case_ids)}cases_{shown}"


def _build_output_paths(base_dir: Path, experiment_name: str) -> RunArtifacts:
    """Create an experiment output directory and artifact paths.

    Args:
        base_dir: Base output directory.
        experiment_name: Name of the experiment run.

    Returns:
        RunArtifacts containing paths for local JSON artifacts.

    """
    output_dir = base_dir / experiment_name
    output_dir.mkdir(parents=True, exist_ok=True)
    return RunArtifacts(
        output_dir=output_dir,
        results_path=output_dir / "results.jsonl",
        summary_path=output_dir / "summary.json",
    )


def _load_dataset_examples(
    dataset_name: str,
    limit: int | None,
) -> list[Example]:
    """Load examples from a LangSmith dataset with an optional limit.

    Args:
        dataset_name: Name of the dataset in LangSmith.
        limit: Maximum number of examples to load, or ``None`` for all.

    Returns:
        List of dataset examples in stable order.

    """
    client = Client()
    examples = client.list_examples(dataset_name=dataset_name)
    loaded: list[Example] = []
    for example in examples:
        loaded.append(example)
        if limit is not None and len(loaded) >= limit:
            break
    return loaded


def _filter_examples_by_case_id(
    examples: list[Example],
    case_ids: list[str] | None,
) -> list[Example]:
    """Restrict examples to the requested ``case_id`` values, if any.

    Args:
        examples: Loaded LangSmith examples.
        case_ids: Case IDs to keep, or ``None`` to keep every example.

    Returns:
        The filtered list of examples, in their original relative order.

    Raises:
        ValueError: If any requested ``case_id`` matches no loaded example.

    """
    if case_ids is None:
        return examples
    wanted = set(case_ids)
    matched = [
        ex for ex in examples if (ex.inputs or {}).get("case_id") in wanted
    ]
    found = {(ex.inputs or {}).get("case_id") for ex in matched}
    missing = wanted - found
    if missing:
        msg = f"No dataset example(s) found for case_id(s): {sorted(missing)}"
        raise ValueError(msg)
    return matched


_BOOKING_TAGS: frozenset[str] = frozenset({"booking", "mixed"})


def _has_booking_cases(examples: Iterable[Example]) -> bool:
    """Return ``True`` if any example carries a booking-path tag.

    Args:
        examples: Loaded LangSmith examples.

    Returns:
        Whether at least one example has a ``"booking"`` or ``"mixed"`` tag.

    """
    for ex in examples:
        inputs = getattr(ex, "inputs", None) or {}
        tags = inputs.get("tags") or []
        if _BOOKING_TAGS.intersection(tags):
            return True
        turns = inputs.get("turns") or []
        if not isinstance(turns, list):
            continue
        for turn in turns:
            if not isinstance(turn, Mapping):
                continue
            route = turn.get("expected_route")
            if isinstance(route, str) and "booking" in route.split("+"):
                return True
    return False


async def _reset_eval_database(cfg: EvalConfig) -> None:
    """Reset the eval database's Neon branch to its parent baseline.

    The ``PGSQL_RW_EVAL_DB_URL``/``PGSQL_RO_EVAL_DB_URL`` override is applied
    separately, unconditionally, near the top of ``main()``: every
    ``load_app_config()`` call needs it, not just booking-case runs, so it
    cannot wait until here (this function only runs when
    ``_has_booking_cases()`` is true).

    Args:
        cfg: The loaded evaluation configuration.

    Raises:
        RuntimeError: If the Neon branch reset fails.

    """
    logger.info(
        "Resetting Neon branch %r in project %r.",
        cfg.neon.branch_name,
        cfg.neon.project_id,
    )
    await reset_neon_branch(cfg.neon, api_key=cfg.neon_api_key)
    logger.info("Eval database ready (Neon branch reset complete).")


def _override_eval_db_url(cfg: EvalConfig) -> None:
    """Point ``PGSQL_RW_DB_URL``/``PGSQL_RO_DB_URL`` at the eval branch.

    Writes ``PGSQL_RW_EVAL_DB_URL`` to ``PGSQL_RW_DB_URL`` and
    ``PGSQL_RO_EVAL_DB_URL`` to ``PGSQL_RO_DB_URL``, then clears the
    ``load_app_config`` cache so the booking agent and the evaluators connect
    to the branch this run resets. Both are required: a local ``.env`` points
    the plain URLs at Production, so silently skipping the override would
    book and cancel real rows there. Called before any Neon reset or
    ``load_app_config()`` call.

    Args:
        cfg: The loaded evaluation configuration.

    Raises:
        RuntimeError: If either eval URL is unset.

    """
    eval_db_url = cfg.pgsql_rw_eval_db_url
    eval_ro_db_url = cfg.pgsql_ro_eval_db_url
    if not eval_db_url or not eval_ro_db_url:
        msg = (
            "PGSQL_RW_EVAL_DB_URL and PGSQL_RO_EVAL_DB_URL must both be set; "
            "without them the run would use PGSQL_RW_DB_URL/PGSQL_RO_DB_URL, "
            "which point at Production locally."
        )
        raise RuntimeError(msg)
    os.environ["PGSQL_RW_DB_URL"] = eval_db_url
    os.environ["PGSQL_RO_DB_URL"] = eval_ro_db_url
    load_app_config.cache_clear()


def _write_summary(path: Path, summary: Mapping[str, object]) -> None:
    """Write a summary JSON file to disk.

    Args:
        path: Output file path.
        summary: Summary payload to serialize.

    """
    with path.open("w", encoding="utf-8") as handle:
        handle.write(json.dumps(summary, ensure_ascii=True, indent=2))


def _write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """Write an iterable of JSON-serializable rows to a JSONL file.

    Args:
        path: Output file path.
        rows: Iterable of mapping rows to serialize.

    """
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(
                json.dumps(row, ensure_ascii=True, default=json_safe) + "\n",
            )


def _parse_args() -> argparse.Namespace:
    """Parse command-line arguments for the evaluation run.

    Returns:
        Parsed argument namespace. The ``config`` attribute holds the path
        string to a TOML configuration file.

    """
    parser = argparse.ArgumentParser(
        description="Run LangSmith evaluations for the hotel agent dataset.",
    )
    parser.add_argument(
        "--config",
        metavar="PATH",
        required=True,
        help=(
            "Path to a TOML configuration file, e.g. "
            "eval/eval_config_smoke.toml or eval/eval_config_full.toml."
        ),
    )
    parser.add_argument(
        "--case-id",
        metavar="CASE_ID",
        action="append",
        default=None,
        help=(
            "Restrict the run to one dataset case_id (e.g. case_0117). "
            "May be passed multiple times to run several specific cases. "
            "Defaults to the full configured dataset when omitted."
        ),
    )
    parser.add_argument(
        "--router-only",
        action="store_true",
        help=(
            "Run only the routing-accuracy evaluator, skipping every other "
            "evaluator (including the LLM judge and Ragas metrics)."
        ),
    )
    parser.add_argument(
        "--no-upload",
        action="store_true",
        help=(
            "Run entirely locally: bypass aevaluate's LangSmith tracing "
            "altogether, so no run traces (and no results) reach LangSmith. "
            "aevaluate's own upload_results=False still traces every target "
            "run due to a hardcoded tracing_context(enabled=True) in the "
            "installed langsmith SDK, so this flag skips aevaluate for the "
            "target/evaluator execution rather than relying on that "
            "parameter. Local results.jsonl/summary.json are written as "
            "usual; the dataset examples are still read from LangSmith "
            "(a lightweight read, not a trace)."
        ),
    )
    return parser.parse_args()


def _log_latency_table(latency: dict[str, object]) -> None:
    """Log per-route p50/p95/p99 latency quantiles as an INFO table.

    Args:
        latency: Dict returned by ``compute_latency_summary``, containing
            a ``"latency_quantiles_ms"`` key with per-route quantile data.

    """
    table = format_latency_table(latency)
    if table:
        logger.info(table)


def _build_aevaluate_kwargs(
    cfg: EvalConfig,
    experiment_name: str,
    metadata: dict[str, object],
    evaluators: list[Any],
    *,
    upload_results: bool,
) -> MutableMapping[str, Any]:
    """Build the keyword-argument dict for ``aevaluate``.

    ``langsmith`` 0.10.18's ``aevaluate`` takes ``experiment_prefix``, not
    ``experiment_name`` (confirmed via ``inspect.signature`` against the
    installed package -- there is no ``experiment_name`` parameter at all).
    If a future ``langsmith`` upgrade renames or adds a parameter, this is
    the one place to update; that's a smaller failure mode than silently
    swallowing the resulting ``TypeError`` behind a signature check that
    always took the same branch.

    Args:
        cfg: Loaded evaluation configuration.
        experiment_name: Formatted experiment name string.
        metadata: Metadata dict for LangSmith experiment tracking.
        evaluators: List of evaluator callables.
        upload_results: The effective upload-results setting for this run
            (``cfg.experiment.upload_results`` unless overridden by
            ``--no-upload``).

    Returns:
        A mapping of keyword arguments ready to unpack into ``aevaluate``.

    """
    return {
        "evaluators": evaluators,
        "max_concurrency": cfg.experiment.max_concurrency,
        "upload_results": upload_results,
        "metadata": metadata,
        "experiment_prefix": experiment_name,
    }


@dataclass(frozen=True)
class _LocalRun:
    """Minimal local stand-in for a LangSmith ``Run``, holding only outputs.

    Evaluators only ever read ``run.outputs`` (see
    ``eval.evaluators._common``), so this needs no other fields;
    ``eval._result_utils`` reads it with ``getattr(run, key, None)``.

    Attributes:
        outputs: The target function's output payload for one example.

    """

    outputs: dict[str, object]


async def _run_locally(
    cfg: EvalConfig,
    examples: list[Example],
    evaluators: list[Any],
) -> list[dict[str, object]]:
    """Run the target and evaluators for every example with no LangSmith tracing.

    Unlike ``aevaluate(..., upload_results=False)`` -- which still traces
    every target run because the installed LangSmith SDK's ``_aforward``
    helper hardcodes ``tracing_context(enabled=True)`` regardless of that
    parameter -- this calls ``run_example`` directly with no tracing wrapper
    at all, so zero requests reach LangSmith's trace-ingestion endpoint.

    Args:
        cfg: Loaded evaluation configuration.
        examples: Dataset examples to evaluate.
        evaluators: Evaluator callables (a mix of sync and async).

    Returns:
        Result-row dicts in the same shape ``build_results_row`` produces
        for `aevaluate`-backed runs.

    """
    semaphore = asyncio.Semaphore(cfg.experiment.max_concurrency)

    async def _run_one(example: Example) -> dict[str, object]:
        async with semaphore:
            return await _run_and_score_example_locally(cfg, example, evaluators)

    return list(await asyncio.gather(*(_run_one(example) for example in examples)))


async def _run_and_score_example_locally(
    cfg: EvalConfig,
    example: Example,
    evaluators: list[Any],
) -> dict[str, object]:
    """Run one dataset example and score it, entirely outside LangSmith tracing.

    Args:
        cfg: Loaded evaluation configuration.
        example: Dataset example to run.
        evaluators: Evaluator callables (a mix of sync and async).

    Returns:
        A result-row dict built via ``build_results_row``.

    """
    error: str | None = None
    run_output: dict[str, object] = {}
    try:
        run_output = await run_example(dict(example.inputs or {}), cfg=cfg)
    except Exception as exc:  # captured as a per-example error, not raised
        error = str(exc)
        logger.exception("Error running example %r locally.", example.id)

    local_run = _LocalRun(outputs=run_output)
    feedback: list[dict[str, object]] = []
    if error is None:
        # Evaluators only read `.outputs`, so `_LocalRun` satisfies `Run`
        # structurally; the cast documents that deliberate stand-in.
        feedback = await _score_example_locally(
            cast("Run", local_run), example, evaluators,
        )

    result: dict[str, object] = {
        "example": example,
        "run": local_run,
        "feedback": feedback,
        "error": error,
    }
    return build_results_row(result)


async def _score_example_locally(
    run: Run,
    example: Example,
    evaluators: list[Any],
) -> list[dict[str, object]]:
    """Apply every evaluator to one run/example pair and flatten their results.

    An evaluator that raises is logged and contributes no feedback for this
    example, as under ``aevaluate``. One failed judge call then leaves a gap
    in that metric's mean instead of ending the whole run.

    Args:
        run: Local ``Run`` stand-in for the completed target execution.
        example: Dataset example being scored.
        evaluators: Evaluator callables (a mix of sync and async).

    Returns:
        Flat list combining every evaluator's per-metric feedback dicts.

    """
    feedback: list[dict[str, object]] = []
    for evaluator in evaluators:
        try:
            response = evaluator(run, example)
            if inspect.isawaitable(response):
                response = await response
        except Exception:  # an evaluator failure skips its metrics only
            logger.exception(
                "Evaluator %r failed on example %r; its metrics are omitted.",
                getattr(evaluator, "func", evaluator),
                example.id,
            )
            continue
        if isinstance(response, list):
            feedback.extend(response)
    return feedback


async def _run_and_write_results(  # noqa: PLR0913
    cfg: EvalConfig,
    artifacts: RunArtifacts,
    examples: list[Example],
    aevaluate_kwargs: MutableMapping[str, Any],
    started_at: datetime,
    *,
    local: bool,
) -> None:
    """Execute evaluation, write results JSONL, and write the summary JSON.

    Constructs ``SummaryContext`` with the actual ``finished_at`` timestamp in
    a ``finally`` block so the timestamp is always accurate regardless of
    whether the run succeeded or failed. The experiment name is read back
    from ``aevaluate_kwargs["experiment_prefix"]``.

    Args:
        cfg: Loaded evaluation configuration (passed to ``run_example``).
        artifacts: Filesystem paths for the output files.
        examples: Dataset examples to evaluate.
        aevaluate_kwargs: Keyword arguments forwarded to ``aevaluate`` (also
            supplies ``evaluators``/``experiment_prefix``/``metadata`` for
            the local path, so the summary looks the same either way).
        started_at: Timestamp when the experiment was started.
        local: When ``True``, bypass ``aevaluate`` entirely via
            ``_run_locally`` so no LangSmith trace requests are made.

    Raises:
        Exception: Re-raises any exception thrown during evaluation or
            result collection after writing an error summary to disk.

    """
    result_rows: list[Any] = []
    caught_exc: BaseException | None = None
    try:
        if local:
            evaluators = cast("list[Any]", aevaluate_kwargs["evaluators"])
            result_rows = await _run_locally(cfg, examples, evaluators)
        else:
            target = partial(run_example, cfg=cfg)
            results = await aevaluate(target, examples, **aevaluate_kwargs)
            if results is not None:
                result_rows.extend([item async for item in results])
            result_rows = [build_results_row(result) for result in result_rows]
        _write_jsonl(artifacts.results_path, result_rows)
    except Exception as exc:
        caught_exc = exc
        raise
    finally:
        exp_name = str(aevaluate_kwargs.get("experiment_prefix") or "")
        run_metadata = aevaluate_kwargs.get("metadata") or {}
        context = SummaryContext(
            dataset_name=cfg.experiment.dataset_name,
            experiment_name=exp_name,
            max_concurrency=cfg.experiment.max_concurrency,
            started_at=started_at,
            finished_at=datetime.now(UTC),
            upload_results=bool(aevaluate_kwargs.get("upload_results")),
            metadata=run_metadata,
        )
        if caught_exc is not None:
            summary: Mapping[str, object] = build_error_summary(context, caught_exc)
        else:
            summary = summarize_results(result_rows, context)
            latency = compute_latency_summary(artifacts.results_path)
            if latency:
                summary = {**summary, **latency}
                _log_latency_table(latency)
        _write_summary(artifacts.summary_path, summary)


def _build_evaluators(cfg: EvalConfig, *, router_only: bool) -> list[Any]:
    """Build the list of evaluators to pass to ``aevaluate``.

    Args:
        cfg: Loaded evaluation configuration, forwarded to evaluators that
            need it.
        router_only: When ``True``, return only the routing-accuracy
            evaluator, skipping every other evaluator (including the LLM
            judge and Ragas metrics).

    Returns:
        List of evaluator callables ready to pass to ``aevaluate``.

    """
    if router_only:
        return [eval_routing_accuracy]
    return [
        eval_routing_accuracy,
        eval_moderation_flags,
        partial(eval_injection_tripwires, cfg=cfg),
        partial(eval_booking_outcome_and_invariants, cfg=cfg),
        partial(eval_booking_expected_search, cfg=cfg),
        partial(eval_llm_rubrics, cfg=cfg),
        partial(eval_rag_metrics_info_turns, cfg=cfg),
        partial(eval_info_reference_subset, cfg=cfg),
        partial(eval_info_expected_filters, cfg=cfg),
        eval_turn_latency,
    ]


async def main() -> None:
    """Run the LangSmith experiment and persist local artifacts."""
    args = _parse_args()
    cfg = load_eval_config(path=args.config)
    _override_eval_db_url(cfg)
    app_cfg = load_app_config()
    started_at = datetime.now(UTC)
    dataset_name = cfg.experiment.dataset_name
    experiment_name = _build_experiment_name(
        cfg.experiment.experiment_prefix,
        _resolve_run_notes(cfg.experiment.run_notes, args.case_id),
        started_at,
    )
    artifacts = _build_output_paths(cfg.experiment.output_dir, experiment_name)

    configure_run_logging(experiment_name, cfg.experiment.log_dir)

    upload_results = cfg.experiment.upload_results and not args.no_upload

    # Setting LANGSMITH_TEST_CACHE enables caching of example runs to reduce cost/time.
    metadata = build_metadata(
        cfg, app_cfg, args.config, upload_results=upload_results,
    )

    evaluators = _build_evaluators(cfg, router_only=args.router_only)
    aevaluate_kwargs = _build_aevaluate_kwargs(
        cfg, experiment_name, metadata, evaluators, upload_results=upload_results,
    )

    examples = _load_dataset_examples(dataset_name, cfg.experiment.limit)
    examples = _filter_examples_by_case_id(examples, args.case_id)
    if _has_booking_cases(examples):
        await _reset_eval_database(cfg)

    await _run_and_write_results(
        cfg, artifacts, examples, aevaluate_kwargs, started_at, local=args.no_upload,
    )


if __name__ == "__main__":
    if platform.system() == "Windows":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    asyncio.run(main())
