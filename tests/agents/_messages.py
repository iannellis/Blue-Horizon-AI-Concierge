"""Message builders shared by the agent tests."""

from __future__ import annotations

import json

from langchain_core.messages import ToolMessage


def search_result(error_kind: str | None) -> ToolMessage:
    """Build a `search_rooms` tool message as the agent's tool node records it.

    Args:
        error_kind: The result's `error_kind`, or None for a successful query.

    Returns:
        ToolMessage: The tool result, its content encoded as JSON.

    """
    payload: dict[str, object] = {"status": "ok", "rows": [], "rowcount": 0}
    if error_kind is not None:
        payload = {"status": "error", "error": "failed", "error_kind": error_kind}
    return ToolMessage(
        content=json.dumps(payload), name="search_rooms", tool_call_id="call-1",
    )
