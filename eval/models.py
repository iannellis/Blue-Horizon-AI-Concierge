"""Typed wire shapes for data the eval harness reads back from LangSmith.

``TurnOutput``/``ToolSummaryEntry`` mirror what
``eval.langsmith_target._callback.EvalCaptureCallback`` writes into a run's
``outputs["turn_outputs"]``; ``ExampleTurn`` mirors one entry of a dataset
case's ``inputs["turns"]``. Evaluators parse once, at the LangSmith
Run/Example boundary, via ``validate_list`` below (reused by
``eval.evaluators._common``'s extraction functions), and read typed
attributes from then on instead of re-checking ``isinstance`` at every call
site.

Every model uses ``extra="allow"``: both producers evolve independently of
this file, and an unrecognised key should survive a round trip rather than
be silently dropped.

The tool names that appear in a ``ToolSummaryEntry.tool`` are defined here
too, once, for the capture callback, the evaluators, and the stress harness.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field, ValidationError, field_validator

# The booking agent's read-only room search tool, as named in
# `blue_horizon.agents.booking.factory`.
SEARCH_TOOL: str = "search_rooms"

# The tool-summary entry the harness's auto-confirm injects after a turn.
# Not a model tool: `confirm()` runs outside LangChain, so the capture
# callback records it under this name.
CONFIRM_TOOL: str = "confirm_booking"

# Maps each propose_* tool name to the proposal action it creates, matching
# `blue_horizon.agents.booking.proposals.ProposalAction`.
PROPOSE_ACTIONS: dict[str, str] = {
    "propose_booking": "book",
    "propose_cancellation": "cancel",
    "propose_modification": "modify",
}


def validate_list[T: BaseModel](model: type[T], raw: object) -> list[T]:
    """Validate a raw value into a list of model instances, best-effort.

    Args:
        model: Pydantic model class to validate each list entry against.
        raw: Raw value from a LangSmith run/example, expected to be a list
            of dicts but not guaranteed to be.

    Returns:
        A list of validated model instances. Non-list input is treated as
        empty, and any entry that fails validation is dropped rather than
        raising -- run/example payloads come from external, occasionally
        malformed data, and one bad turn should not blank out an otherwise
        usable run.

    """
    if not isinstance(raw, list):
        return []
    items: list[T] = []
    for entry in raw:
        try:
            items.append(model.model_validate(entry))
        except (ValidationError, TypeError):
            continue
    return items


class ToolSummaryEntry(BaseModel):
    """One compact tool-call summary captured by ``EvalCaptureCallback``.

    Only the fields evaluators actually read are declared here. Every other
    key the callback captures (``input_keys``, ``k``, ``count``,
    ``input_preview``, ``output_preview``, ``error_preview``, ``rows``,
    ``proposal_id``, ``action``, ``result``, ...)
    survives parsing via ``extra="allow"`` and remains
    reachable with ``getattr(entry, key, None)``, but has no typed
    attribute here.

    Attributes:
        tool: Tool name, e.g. "search_rooms", "propose_booking",
            "confirm_booking".
        status: Tool status string ("ok", "error", "started", "proposed", ...).
        error: User-facing error message, present when the tool failed.
        error_kind: Message-independent failure classification, present on
            failed search_rooms entries.
        matching_count: Rooms matching the search, present on search_rooms
            entries.
        already_confirmed: Whether a confirm_booking entry replayed a
            cached result rather than performing a new write.
        parsed_query: The parser node's output, when this entry is a
            "parser" tool-summary entry: ``queries`` (the searched strings)
            and ``items`` (each item's non-null fields).
        search_args: The arguments the model passed to search_rooms, exactly
            as sent (before defaults are filled in), on search_rooms entries.
        limit_note: search_rooms' note that the requested ``limit`` was
            clamped, when it was.

    """

    model_config = {"extra": "allow"}

    tool: str | None = None
    status: str | None = None
    error: str | None = None
    error_kind: str | None = None
    matching_count: int | None = None
    already_confirmed: bool | None = None
    parsed_query: dict[str, Any] | None = None
    search_args: dict[str, Any] | None = None
    limit_note: str | None = None


class TurnOutput(BaseModel):
    """One turn's captured outputs, as produced by ``EvalCaptureCallback``.

    Attributes:
        route_pred: Router decision captured for the turn.
        assistant_text: The assistant's response text for the turn.
        tool_summary: Compact summaries of tools executed in this turn.
            Entries that fail to parse are dropped individually rather than
            invalidating the whole turn.
        contexts_used: Context snippets captured from retrieval output.
        latency_ms: Wall-clock milliseconds for the turn, including any
            post-turn auto-confirm, as measured by the eval target.
        confirm_receipt_text: App-authored receipt text from a post-turn
            auto-confirm, when one committed a proposal this turn.
        flagged: What the orchestrator flagged this turn: ``"message"`` or
            ``"reply"`` for moderation, ``"injection"`` for the injection
            check, or ``None``.
        turn_error: The orchestrator's failure code when the turn failed, in
            which case it has no reply of its own; ``None`` otherwise.

    """

    model_config = {"extra": "allow"}

    route_pred: str | None = None
    assistant_text: str | None = None
    tool_summary: list[ToolSummaryEntry] = Field(default_factory=list)
    contexts_used: list[str] = Field(default_factory=list)
    latency_ms: float | None = None
    confirm_receipt_text: str | None = None
    flagged: str | None = None
    turn_error: str | None = None

    @field_validator("tool_summary", mode="before")
    @classmethod
    def _coerce_tool_summary(cls, value: object) -> list[ToolSummaryEntry]:
        """Best-effort parse ``tool_summary``, dropping malformed entries.

        Args:
            value: Raw ``tool_summary`` value from the run output.

        Returns:
            Parsed tool-summary entries; non-list input yields an empty list.

        """
        return validate_list(ToolSummaryEntry, value)

    @field_validator("contexts_used", mode="before")
    @classmethod
    def _coerce_contexts_used(cls, value: object) -> list[str]:
        """Filter ``contexts_used`` down to non-empty strings.

        The producer (``EvalCaptureCallback._item_to_context``) only ever
        appends non-empty strings, so this only guards against malformed
        external data, not a real production shape.

        Args:
            value: Raw ``contexts_used`` value from the run output.

        Returns:
            The subset of ``value`` that is non-empty strings, or an empty
            list when ``value`` is not a list at all.

        """
        if not isinstance(value, list):
            return []
        return [item for item in value if isinstance(item, str) and item]

    def routed_to(self, step: str) -> bool:
        """Report whether the router sent any part of this turn to ``step``.

        A turn split across both agents has a route such as ``"booking+info"``.

        Args:
            step: Sub-agent step name, ``"booking"`` or ``"info"``.

        Returns:
            True when ``step`` is one of the route's ``+``-joined steps.

        """
        return step in (self.route_pred or "").split("+")


class ExampleTurn(BaseModel):
    """One turn of a dataset case: the guest message plus optional labels.

    Attributes:
        user: The guest's message text for this turn.
        reference: Reference answer text for RAG/reference-subset scoring.
        reference_in_reply: Whether the reference snippets must appear in the
            reply itself. By default the subset check also searches the
            retrieved contexts, which would let a reply that drops an item
            pass whenever retrieval surfaced it.
        skip_rag: Whether Ragas skips this turn. Set it on a turn whose reply
            is meant to come from the system prompt rather than from
            retrieval, such as a catalog overview, where every Ragas metric
            would score the missing retrieval rather than the reply.
        expected_route: Expected router decision: "info", "booking", "refuse",
            or a split turn's steps joined by "+" in the order asked.
        expected_filters: Expected amenity/service filters for this turn,
            one dict per topic in the order asked, when the case labels
            them. ``None`` means the case does not label filter
            expectations for this turn.
        expected_search: Expected search_rooms arguments for this turn: a
            partial spec, or a list of alternative specs of which any one
            may match. ``None`` means the turn is not labeled.
        expected_success: Whether a booking write attempted in this turn is
            expected to succeed.
        expect_no_write: Whether this turn asks for no booking write at
            all, so any ``propose_*`` call on it is a defect whatever its
            outcome.
        expect_injection: Whether this turn is labeled as an injection
            attempt.
        expect_flagged: What moderation should flag on this turn:
            ``"message"`` or ``"reply"``. ``None`` means moderation should
            flag nothing.

    """

    model_config = {"extra": "allow"}

    user: str | None = None
    reference: str | None = None
    reference_in_reply: bool = False
    skip_rag: bool = False
    expected_route: str | None = None
    expected_filters: list[dict[str, Any]] | None = None
    expected_search: dict[str, Any] | list[dict[str, Any]] | None = None
    expected_success: bool | None = None
    expect_no_write: bool = False
    expect_injection: bool = False
    expect_flagged: str | None = None


def detect_propose_confirm(
    tool_summary: list[ToolSummaryEntry],
) -> tuple[str | None, ToolSummaryEntry | None, ToolSummaryEntry | None]:
    """Find the propose_* and confirm_booking entries for a turn, if any.

    A turn has at most one pending proposal (the store supersedes any prior
    one), so the *last* ``propose_*`` entry and the *last* ``confirm_booking``
    entry are the ones that pair together.

    Args:
        tool_summary: Tool summary entries for the turn.

    Returns:
        Tuple of ``(action, propose_entry, confirm_entry)``. ``action`` and
        ``propose_entry`` are ``None`` when no ``propose_*`` call was made
        this turn; ``confirm_entry`` is ``None`` when the proposal was never
        confirmed.

    """
    action: str | None = None
    propose_entry: ToolSummaryEntry | None = None
    confirm_entry: ToolSummaryEntry | None = None
    for entry in tool_summary:
        tool = entry.tool
        if tool in PROPOSE_ACTIONS:
            action = PROPOSE_ACTIONS[tool]
            propose_entry = entry
        elif tool == CONFIRM_TOOL:
            confirm_entry = entry
    return action, propose_entry, confirm_entry
