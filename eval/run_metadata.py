"""Build the metadata attached to a LangSmith experiment and its summary.json.

Answers "what exactly produced these scores": commit and dirty-tree state,
dataset and concurrency shape, every model in the call path, and content
fingerprints of the config and prompt files.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING

from langsmith import env as ls_env

from blue_horizon.agents.prompt_utils import load_packaged_text, prompt_resource_path
from blue_horizon.config import app_config_source_text
from eval.config import eval_config_source_text

if TYPE_CHECKING:
    from blue_horizon.config import AppConfig
    from eval.config import EvalConfig


def build_metadata(
    cfg: EvalConfig,
    app_cfg: AppConfig,
    eval_config_path: str,
    *,
    upload_results: bool,
) -> dict[str, object]:
    """Build the metadata dictionary attached to the LangSmith experiment.

    Combines everything needed to answer "what exactly produced these
    scores": the commit and dirty-tree state, the dataset/concurrency shape,
    every model (and reasoning effort) in the call path, and content
    fingerprints of the config/prompt files. LangSmith only auto-attaches
    the commit -- none of the rest is visible without this.

    Args:
        cfg: Loaded evaluation configuration.
        app_cfg: Loaded application configuration.
        eval_config_path: The ``--config`` path passed on the command line.
        upload_results: The effective upload-results setting for this run
            (``cfg.experiment.upload_results`` unless overridden by
            ``--no-upload``), recorded here so the local summary reflects
            what actually happened rather than only what was configured.

    Returns:
        Metadata payload for LangSmith experiment tracking and the local
        summary.json, with empty/``None`` values dropped.

    """
    metadata: dict[str, object] = {
        **_git_metadata(),
        **_experiment_metadata(cfg, upload_results=upload_results),
        **_model_metadata(app_cfg, cfg),
        **_config_fingerprint_metadata(app_cfg, eval_config_path),
    }
    return _drop_empty(metadata)


def _git_metadata() -> dict[str, object]:
    """Capture the repository commit and dirty-tree state for the run.

    Uses ``langsmith.env.get_git_info``, the same helper LangSmith itself
    calls when auto-attaching a ``git`` block to the experiment -- so
    ``git_sha`` always matches the commit LangSmith's UI links to. Also
    mirrors it into ``summary.json`` locally, which LangSmith's auto-attached
    block never reaches. Note this is always ``HEAD``: with a dirty working
    tree, the linked commit is not the code that actually ran, which is why
    ``git_dirty`` is recorded alongside it.

    Returns:
        Mapping with ``git_sha`` (full commit SHA) and ``git_dirty``.

    """
    git_info = ls_env.get_git_info()
    return {
        "git_sha": git_info.get("commit"),
        "git_dirty": git_info.get("dirty"),
    }


def _experiment_metadata(
    cfg: EvalConfig,
    *,
    upload_results: bool,
) -> dict[str, object]:
    """Capture dataset identity and run-shape settings for the experiment.

    Args:
        cfg: Loaded evaluation configuration.
        upload_results: The effective upload-results setting for this run.

    Returns:
        Mapping describing which dataset ran, at what concurrency, and
        whether results were uploaded.

    """
    return {
        "dataset_name": cfg.experiment.dataset_name,
        "dataset_limit": cfg.experiment.limit,
        "max_concurrency": cfg.experiment.max_concurrency,
        "upload_results": upload_results,
    }


def _model_metadata(app_cfg: AppConfig, cfg: EvalConfig) -> dict[str, object]:
    """Capture every LLM/embedding model actually used by the run.

    Includes the reasoning-effort hint for the four OpenAI chat models
    (router, injection check, info, booking); the judge and Ragas models are
    Gemini-backed, and this codebase has no reasoning-effort knob for them.

    Args:
        app_cfg: Loaded application configuration (router/info/booking models).
        cfg: Loaded evaluation configuration (judge/Ragas models).

    Returns:
        Mapping of model-identity fields.

    """
    return {
        "router_model": app_cfg.orchestration.llm.model,
        "router_reasoning_effort": app_cfg.orchestration.llm.reasoning_effort,
        "injection_check_model": app_cfg.orchestration.injection_check_llm.model,
        "injection_check_reasoning_effort": (
            app_cfg.orchestration.injection_check_llm.reasoning_effort
        ),
        "info_model": app_cfg.info.llm.model,
        "info_reasoning_effort": app_cfg.info.llm.reasoning_effort,
        "info_embeddings_model": app_cfg.info.embeddings.model,
        "booking_model": app_cfg.booking.llm.model,
        "booking_reasoning_effort": app_cfg.booking.llm.reasoning_effort,
        "judge_model": cfg.judge.model,
        "ragas_llm_model": cfg.ragas.llm_model,
        "ragas_embedding_model": cfg.ragas.embedding_model,
    }


def _config_fingerprint_metadata(
    app_cfg: AppConfig,
    eval_config_path: str,
) -> dict[str, object]:
    """Fingerprint the config and prompt files that shaped this run.

    ``git_sha`` alone does not prove what actually ran: a dirty working tree
    or a ``--config`` override can change behavior without changing the
    commit. Hashing the resolved file contents catches both.

    Args:
        app_cfg: Loaded application configuration, used to resolve which
            prompt files were actually read.
        eval_config_path: The ``--config`` path passed on the command line.

    Returns:
        Mapping of short content-hash fingerprints.

    """
    return {
        "app_config_sha256": _hash_text(app_config_source_text()),
        "eval_config_sha256": _hash_text(eval_config_source_text(eval_config_path)),
        **_prompt_fingerprint_metadata(app_cfg),
    }


def _prompt_fingerprint_metadata(app_cfg: AppConfig) -> dict[str, object]:
    """Fingerprint each system/parser prompt actually used by the agents.

    Hashed separately per prompt, rather than one combined hash, so a diff
    between two runs' metadata points at which specific prompt changed
    instead of just "something in the prompts changed".

    Args:
        app_cfg: Loaded application configuration.

    Returns:
        Mapping of per-prompt short content-hash fingerprints.

    """
    orchestration_prompts = app_cfg.orchestration.prompts
    info_prompts = app_cfg.info.prompts
    booking_prompts = app_cfg.booking.prompts
    return {
        "router_prompt_sha256": _hash_text(
            load_packaged_text(
                prompt_resource_path(
                    orchestration_prompts.folder,
                    orchestration_prompts.orchestration_prompt_filename,
                ),
            ),
        ),
        "injection_check_prompt_sha256": _hash_text(
            load_packaged_text(
                prompt_resource_path(
                    orchestration_prompts.folder,
                    orchestration_prompts.injection_check_prompt_filename,
                ),
            ),
        ),
        "info_system_prompt_sha256": _hash_text(
            load_packaged_text(
                prompt_resource_path(
                    info_prompts.folder,
                    info_prompts.system_prompt_filename,
                ),
            ),
        ),
        "info_parser_prompt_sha256": _hash_text(
            load_packaged_text(
                prompt_resource_path(
                    info_prompts.folder,
                    info_prompts.parser_prompt_filename,
                ),
            ),
        ),
        "booking_prompt_sha256": _hash_text(
            load_packaged_text(
                prompt_resource_path(
                    booking_prompts.folder,
                    booking_prompts.system_prompt_filename,
                ),
            ),
        ),
    }


def _hash_text(text: str) -> str:
    """Compute a short content fingerprint for a text blob.

    Args:
        text: Text to hash.

    Returns:
        The first 12 hex characters of the text's SHA-256 digest.

    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def _drop_empty(metadata: dict[str, object]) -> dict[str, object]:
    """Drop ``None``/empty-string values from a metadata mapping.

    Keeps falsy-but-meaningful values (``False``, ``0``) that a plain
    truthiness filter would silently discard.

    Args:
        metadata: Metadata mapping to filter.

    Returns:
        Filtered mapping containing only meaningfully-set values.

    """
    return {
        key: value
        for key, value in metadata.items()
        if value is not None and value != ""
    }
