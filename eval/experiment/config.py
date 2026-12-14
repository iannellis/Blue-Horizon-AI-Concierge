"""Configuration for the LangSmith experiment harness.

``eval_config.toml`` holds one ``[datasets.<role>]`` table per dataset role
(``smoke``, ``full``); the role chosen at load time supplies the experiment's
dataset name, prefix and notes.
"""

from __future__ import annotations

import tomllib
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import Field, field_validator

from blue_horizon.config import FrozenModel, NonNegInt, PositiveInt
from eval.core.config import (
    EvalDbSettings,
    NeonConfig,
    OrchestrationConfig,
    resolve_path,
)


class ExperimentConfig(FrozenModel):
    """Configuration for LangSmith experiment execution.

    Attributes:
        dataset_name: LangSmith dataset name to evaluate.
        experiment_prefix: Prefix used when generating experiment names.
        run_notes: Optional run notes appended to experiment names.
        max_concurrency: Maximum concurrent evaluations.
        output_dir: Base directory for local artifacts.
        log_dir: Directory for evaluation logs.
        upload_results: Whether to upload results to LangSmith.
        limit: Optional limit on the number of dataset examples to run.

    """

    dataset_name: str
    experiment_prefix: str
    run_notes: str | None = None
    max_concurrency: PositiveInt
    output_dir: Path
    log_dir: Path
    upload_results: bool
    limit: int | None = None

    @field_validator("run_notes", "limit", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        """Convert empty strings to None for optional fields."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    _normalize_output_paths = field_validator(
        "output_dir", "log_dir", mode="before",
    )(resolve_path)


class EvaluatorLimitsConfig(FrozenModel):
    """Limits controlling judge LLM inputs and stored evaluator output sizes.

    Attributes:
        context_max_chars: Maximum characters per context snippet passed to the
            judge LLM.
        context_max_items: Maximum number of context snippets passed to the
            judge LLM per turn.
        assistant_max_chars: Maximum characters from assistant text passed to
            the judge LLM.
        user_max_chars: Maximum characters from user text passed to the judge
            LLM.
        info_filter_failures_max: Max stored failures for info filter checks.
        search_filter_failures_max: Max stored failures for search_rooms
            argument checks.
        json_value_max: Maximum characters for JSON-encoded evaluator values.
        rag_per_turn_json_max: Maximum characters for per-turn RAG JSON values.
        tripwire_hits_max: Maximum tripwire hits to store.

    """

    context_max_chars: PositiveInt
    context_max_items: PositiveInt
    assistant_max_chars: PositiveInt
    user_max_chars: PositiveInt
    info_filter_failures_max: PositiveInt
    search_filter_failures_max: PositiveInt
    json_value_max: PositiveInt
    rag_per_turn_json_max: PositiveInt
    tripwire_hits_max: PositiveInt


class JudgeConfig(FrozenModel):
    """Configuration for the LLM-as-judge evaluator.

    Attributes:
        model: Judge model name.
        info_cards_max: Maximum number of amenity/service cards the information
            agent is instructed to present per response. The judge uses this to
            avoid penalising the agent for not listing every valid option.

    """

    model: str
    info_cards_max: PositiveInt


class RagasConfig(FrozenModel):
    """Configuration for Ragas metrics evaluation.

    Attributes:
        turns_max: Maximum number of turns to score.
        contexts_max: Maximum retrieved contexts per turn.
        context_chars: Maximum characters per context.
        query_chars: Maximum characters for the user query.
        response_chars: Maximum characters for the assistant response.
        reference_chars: Maximum characters for the reference answer.
        llm_model: Model name for the Ragas LLM backend.
        llm_max_tokens: Maximum output tokens for the Ragas LLM.
        embedding_model: Model name for the Ragas embeddings backend.
        custom_precision_prompt: Whether to replace the stock Ragas
            context-precision prompt with the hotel-tuned variant that scores
            multi-part questions clause by clause.
        no_match_reference: Reference answer text marking a turn whose expected
            answer is "nothing matched". No Ragas metric is scored for turns
            whose reference consists solely of this sentinel. Empty disables
            the skip.
        retry_attempts: Total attempts per metric call, counting the first,
            when Gemini returns a transient error (429 or 5xx).
        retry_backoff_s: Multiplier for the randomized exponential wait
            between attempts.
        retry_backoff_max_s: Upper bound on any single wait between attempts.

    """

    turns_max: NonNegInt
    contexts_max: NonNegInt
    context_chars: NonNegInt
    query_chars: NonNegInt
    response_chars: NonNegInt
    reference_chars: NonNegInt
    llm_model: str
    llm_max_tokens: PositiveInt
    embedding_model: str
    custom_precision_prompt: bool = False
    no_match_reference: str = ""
    retry_attempts: PositiveInt = 5
    retry_backoff_s: Annotated[float, Field(ge=0.0)] = 2.0
    retry_backoff_max_s: Annotated[float, Field(ge=0.0)] = 30.0


class EvalConfig(EvalDbSettings):
    """Parsed evaluation configuration container.

    TOML configuration is loaded via ``load_eval_config()``.  Environment
    variables are read from the process environment or a ``.env`` file.

    Attributes:
        experiment: Experiment execution settings.
        evaluator_limits: Limits used by evaluators and summaries.
        neon: Neon branch reset configuration for eval runs.
        orchestration: Orchestration readiness timing.
        judge: Judge model configuration.
        ragas: Ragas scoring configuration.

    """

    experiment: ExperimentConfig
    evaluator_limits: EvaluatorLimitsConfig
    neon: NeonConfig
    orchestration: OrchestrationConfig
    judge: JudgeConfig
    ragas: RagasConfig


@lru_cache(maxsize=1)
def load_eval_config(path: Path | str, dataset: str) -> EvalConfig:
    """Load evaluation configuration from a TOML file.

    Args:
        path: Path to the TOML file, e.g. ``eval/experiment/eval_config.toml``.
        dataset: Dataset role, a key of the TOML's ``[datasets]`` table. Its
            table supplies the LangSmith dataset name, experiment prefix and
            run notes.

    Returns:
        Parsed EvalConfig instance.

    Raises:
        RuntimeError: If ``path`` does not point to an existing file.

    """
    data = tomllib.loads(eval_config_source_text(path))
    data["experiment"].update(data.pop("datasets")[dataset])
    return EvalConfig.model_validate(data)


def eval_config_source_text(path: Path | str) -> str:
    """Read the raw TOML source text backing the evaluation configuration.

    Exposed separately from ``load_eval_config`` so callers that need to
    fingerprint the exact configuration in effect (e.g. attaching a content
    hash to eval-run metadata) can do so without re-parsing it. There is no
    default file: the caller must name the config.

    Args:
        path: Path to the TOML file, e.g. ``eval/experiment/eval_config.toml``.

    Returns:
        The raw, unparsed TOML text.

    Raises:
        RuntimeError: If ``path`` does not point to an existing file.

    """
    target = Path(path).expanduser().resolve()
    if not target.is_file():
        msg = f"Config file not found: {target}"
        raise RuntimeError(msg)
    return target.read_text(encoding="utf-8")
