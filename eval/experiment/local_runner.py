"""Run and score dataset examples locally, without uploading to LangSmith.

Used when ``upload_results`` is off: the target and evaluators are called
directly, so no trace requests reach LangSmith.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

from eval.experiment.results.rows import build_results_row
from eval.experiment.target import run_example

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.experiment.config import EvalConfig

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class _LocalRun:
    """Minimal local stand-in for a LangSmith ``Run``, holding only outputs.

    Evaluators only ever read ``run.outputs`` (see
    ``eval.evaluators._common``), so this needs no other fields;
    ``eval.experiment.results.rows`` reads it with ``getattr(run, key, None)``.

    Attributes:
        outputs: The target function's output payload for one example.

    """

    outputs: dict[str, object]


async def run_locally(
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
