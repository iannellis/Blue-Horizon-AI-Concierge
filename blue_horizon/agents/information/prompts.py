"""Prompt rendering for the information RAG agent."""

from __future__ import annotations

from blue_horizon.agents.prompt_utils import load_prompt_template


def build_system_prompt(
    *,
    top_k: int,
    catalog_categories: list[str],
    prompt_resource: str,
) -> str:
    """Render the system prompt with runtime substitutions.

    Args:
        top_k: Maximum number of retrieval items referenced by the prompt.
        catalog_categories: Every amenity category and service type in the
            catalog, so overview questions can be answered in full.
        prompt_resource: Package resource path to the prompt template file.

    Returns:
        Rendered system prompt with runtime placeholders filled in.

    Raises:
        FileNotFoundError: If the prompt template resource cannot be located.
        RuntimeError: If the template cannot be loaded or substituted.

    """
    template = load_prompt_template(prompt_resource)
    return template.safe_substitute(
        top_k=top_k,
        catalog_categories=", ".join(catalog_categories),
    )
