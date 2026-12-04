"""LangSmith evaluation target and shared orchestration manager.

Provides ``run_example()`` (the async target for LangSmith evaluate/aevaluate)
and ``ensure_orchestration_ready()`` (the shared singleton initializer).
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from blue_horizon.config import load_app_config
from eval.langsmith_target._callback import EvalCaptureCallback
from eval.models import CONFIRM_TOOL
from eval.orchestration import (
    auto_confirm_pending_proposal,
    extract_assistant_text_from_result,
    start_orchestration,
)

if TYPE_CHECKING:
    from blue_horizon.agents.orchestration import OrchestrationManager
    from eval.config import EvalConfig

logger = logging.getLogger(__name__)

_ORCHESTRATION_LOCK = asyncio.Lock()
_ORCHESTRATION: OrchestrationManager | None = None

_ROUTE_KEY = "route"  # key from orchestration.py

# Case tag that opts a case out of post-turn auto-confirmation, so a
# `propose_*` call is left pending rather than always committed -- the only
# way to represent abandonment or supersession without a browser.
_NO_AUTO_CONFIRM_TAG = "no_auto_confirm"

# Replaced in a turn's text by the confirmation number of the case's most
# recent auto-confirmed booking. The app authors that number at confirm time,
# so a dataset cannot spell it out in advance.
_CONFIRMATION_NUMBER_PLACEHOLDER = "{confirmation_number}"


def _customer_id_for_case(case_id: str, seeded_customer_count: int) -> int:
    """Deterministically assign one of the seeded guests to a case.

    Deterministic (not random) so a re-run of the same case exercises the
    same guest, and stable across processes without any shared counter.

    Args:
        case_id: Dataset case identifier.
        seeded_customer_count: Number of seeded guests to pick from. Should
            be `AppConfig.load_data.booking_pgsql.seeded_customer_count`, the
            same value `booking_pgsql.py` used to decide which customers got
            the low `customer_id` block, so this never picks an id outside
            the actually-seeded range.

    Returns:
        int: A customer_id in `[1, seeded_customer_count]`.

    """
    digest = hashlib.sha256(case_id.encode("utf-8")).hexdigest()
    return (int(digest, 16) % seeded_customer_count) + 1


async def run_example(
    example: dict[str, Any],
    *,
    cfg: EvalConfig,
) -> dict[str, Any]:
    """Run a single LangSmith example through the orchestration pipeline.

    Each case is deterministically assigned one of the seeded guests (see
    `_customer_id_for_case`), and after every turn any proposal left pending
    is auto-confirmed -- the harness's stand-in for a human clicking Confirm
    -- unless the case carries the `"no_auto_confirm"` tag, which leaves a
    turn's proposal pending so a case can model abandonment or supersession
    instead of a completed write.

    A turn may contain `{confirmation_number}`, which is replaced by the
    confirmation number of the most recent booking this case confirmed, so a
    later turn can refer to it the way a guest would.

    Args:
        example: LangSmith dataset example input containing case_id, turns, and tags.
        cfg: Evaluation configuration for orchestration setup.

    Returns:
        Dict containing turn outputs and case tags.

    Raises:
        KeyError: If required keys are missing from the example.

    """
    case_id = str(example["case_id"])
    turns = example["turns"]
    case_tags_raw = example.get("tags") or []
    case_tags = list(case_tags_raw)
    auto_confirm = _NO_AUTO_CONFIRM_TAG not in case_tags

    orchestration_mgr = await ensure_orchestration_ready(cfg)

    thread_id = uuid4().hex
    seeded_customer_count = (
        load_app_config().load_data.booking_pgsql.seeded_customer_count
    )
    customer_id = _customer_id_for_case(case_id, seeded_customer_count)

    turn_outputs: list[dict[str, Any]] = []
    confirmation_number: str | None = None

    for turn_index, turn in enumerate(turns):
        user_text = str(turn["user"])
        if confirmation_number is not None:
            user_text = user_text.replace(
                _CONFIRMATION_NUMBER_PLACEHOLDER, confirmation_number,
            )
        callback = EvalCaptureCallback()
        tags = ["eval", f"case:{case_id}", f"turn:{turn_index}", *case_tags]
        metadata = {
            "case_id": case_id,
            "turn_index": turn_index,
        }

        _t0 = asyncio.get_running_loop().time()
        result = await orchestration_mgr.ainvoke(
            thread_id=thread_id,
            user_text=user_text,
            customer_id=customer_id,
            callbacks=[callback],
            tags=tags,
            metadata=metadata,
        )
        if auto_confirm:
            # The harness's stand-in for a human clicking Confirm -- see
            # eval.orchestration for why this cannot be skipped
            # in favor of reading proposals.py state directly.
            await auto_confirm_pending_proposal(
                orchestration_mgr,
                thread_id=thread_id,
                customer_id=customer_id,
                callback=callback,
            )
            confirmation_number = (
                _booked_confirmation_number(callback) or confirmation_number
            )
        latency_ms = (asyncio.get_running_loop().time() - _t0) * 1000.0

        assistant_text = extract_assistant_text_from_result(result)

        route_pred = callback.route_pred
        if route_pred is None:
            fallback_route = result.get(_ROUTE_KEY)
            if isinstance(fallback_route, str):
                route_pred = fallback_route

        turn_outputs.append(
            {
                "assistant_text": assistant_text,
                # Set when the orchestrator reports the turn failed; the
                # failed turn then has no reply of its own in `messages`.
                "turn_error": result.get("turn_error"),
                "flagged": result.get("flagged"),
                "route_pred": route_pred,
                "tool_summary": callback.tool_summary,
                "contexts_used": callback.contexts_used,
                "latency_ms": latency_ms,
                "confirm_receipt_text": callback.confirm_receipt_text,
            },
        )

    return {
        "turn_outputs": turn_outputs,
        "case_tags": case_tags,
    }


def _booked_confirmation_number(callback: EvalCaptureCallback) -> str | None:
    """Return the confirmation number of a booking confirmed during a turn.

    Args:
        callback: The turn's capture callback, after auto-confirm ran.

    Returns:
        str | None: The number from the turn's confirmed `book` write, or
            None if the turn confirmed no booking.

    """
    for entry in callback.tool_summary:
        if entry.get("tool") == CONFIRM_TOOL and entry.get("action") == "book":
            number = entry.get("result", {}).get("confirmation_number")
            if number:
                return str(number)
    return None


async def ensure_orchestration_ready(cfg: EvalConfig) -> OrchestrationManager:
    """Ensure the shared orchestration manager is initialized and ready.

    Started once per process and shared by every concurrent `run_example`
    call. The manager is constructed with ``pgsql_rw_eval_db_url`` and
    ``pgsql_ro_eval_db_url`` from the eval config, so the booking agent's
    write pool uses the same read-write database that ``search_rooms`` reads
    from via the read-only role. `run_experiment.main` refuses to start
    unless both are set (see `eval.eval_db.use_eval_database`); there is no
    fallback to ``PGSQL_RW_DB_URL`` / ``PGSQL_RO_DB_URL``.

    Args:
        cfg: Evaluation configuration with orchestration settings and DB URLs.

    Returns:
        The shared OrchestrationManager instance.

    Raises:
        RuntimeError: If either eval database URL is unset, or the
            orchestration manager does not become ready in time.

    """
    global _ORCHESTRATION  # noqa: PLW0603
    if _ORCHESTRATION is not None:
        return _ORCHESTRATION

    async with _ORCHESTRATION_LOCK:
        if _ORCHESTRATION is not None:
            return _ORCHESTRATION
        rw_db_url = cfg.pgsql_rw_eval_db_url
        ro_db_url = cfg.pgsql_ro_eval_db_url
        if not rw_db_url or not ro_db_url:
            msg = "PGSQL_RW_EVAL_DB_URL and PGSQL_RO_EVAL_DB_URL must both be set."
            raise RuntimeError(msg)
        try:
            _ORCHESTRATION = await start_orchestration(
                rw_db_url=rw_db_url,
                ro_db_url=ro_db_url,
                ready_timeout_s=cfg.orchestration.ready_timeout_s,
            )
        except TimeoutError as exc:
            msg = "OrchestrationManager did not become ready within timeout."
            raise RuntimeError(msg) from exc

    return _ORCHESTRATION
