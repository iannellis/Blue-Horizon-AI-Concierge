"""Orchestration agent package.

Re-exports the public API so callers can use the same import paths as before::

    from blue_horizon.agents.orchestration import OrchestrationManager
    from blue_horizon.agents.orchestration import format_chat_response
"""

from blue_horizon.agents.orchestration.formatting import format_chat_response
from blue_horizon.agents.orchestration.manager import (
    OrchestrationManager,
    Readiness,
    ThreadBusyError,
    proposal_event,
)
from blue_horizon.agents.orchestration.models import turn_error_message

__all__ = [
    "OrchestrationManager",
    "Readiness",
    "ThreadBusyError",
    "format_chat_response",
    "proposal_event",
    "turn_error_message",
]
