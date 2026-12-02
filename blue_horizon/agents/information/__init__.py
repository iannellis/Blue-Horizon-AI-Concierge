"""Information RAG agent package.

Re-exports the entry points the orchestrator builds the agent from:

    from blue_horizon.agents.information import InfoRagResources, build_info_agent
"""

from blue_horizon.agents.information.factory import build_info_agent
from blue_horizon.agents.information.resources import InfoRagResources

__all__ = ["InfoRagResources", "build_info_agent"]
