"""Tests for EvalCaptureCallback's capture of the info parse node.

The parser entry's ``parsed_query["items"]`` is what the expected-filters
evaluator scores, so its shape is checked here.
"""

# ruff: noqa: S101

from __future__ import annotations

import asyncio
from uuid import uuid4

from blue_horizon.agents.information.models import ParsedItem
from eval.langsmith_target import EvalCaptureCallback


def test_parse_node_output_becomes_parser_entry_with_items() -> None:
    """Each item keeps only its non-null fields; queries list the strings."""
    callback = EvalCaptureCallback()

    asyncio.run(
        callback.on_chain_end(
            {
                "items": [
                    ParsedItem(query="snack", max_price=20),
                    ParsedItem(query="spa"),
                ],
                "query_vectors": [],
                "dropped_queries": [],
            },
            run_id=uuid4(),
        ),
    )

    assert callback.tool_summary == [
        {
            "tool": "parser",
            "status": "ok",
            "parsed_query": {
                "queries": ["snack", "spa"],
                "items": [{"query": "snack", "max_price": 20}, {"query": "spa"}],
            },
        },
    ]
