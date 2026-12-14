"""Shared constants and utilities for Blue Horizon evaluators."""

from __future__ import annotations

import logging
from functools import cache
from typing import TYPE_CHECKING, cast

from google.genai import errors as genai_errors
from langchain_google_genai import ChatGoogleGenerativeAI
from pydantic import BaseModel
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from eval.core.models import ExampleTurn, TurnOutput, validate_list
from eval.core.utils import truncate

if TYPE_CHECKING:
    from langchain_core.language_models.chat_models import BaseChatModel
    from langsmith.schemas import Example, Run

    from eval.experiment.config import RagasConfig

logger = logging.getLogger(__name__)

# Gemini status codes worth another attempt: rate limiting and server-side
# failures. Anything else (a bad request, a denied key) fails the same way twice.
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


def iter_turn_outputs(run: Run) -> list[TurnOutput]:
    """Extract and parse the turn_outputs list from a LangSmith run.

    Args:
        run: LangSmith run object.

    Returns:
        List of parsed turn outputs (empty if missing or invalid; a
        malformed entry is dropped individually rather than failing the
        whole run -- see `eval.core.models.validate_list`).

    """
    outputs = run.outputs or {}
    return validate_list(TurnOutput, outputs.get("turn_outputs"))


def get_example_turns(example: Example) -> list[ExampleTurn]:
    """Extract and parse the turns list from a LangSmith example input.

    Args:
        example: LangSmith example object.

    Returns:
        List of parsed example turns (empty if missing or invalid).

    """
    inputs = example.inputs or {}
    return validate_list(ExampleTurn, inputs.get("turns"))


def rag_extract_reference(
    example_turn: ExampleTurn,
    max_chars: int,
) -> str | None:
    """Extract a reference answer for a turn if available.

    Args:
        example_turn: Parsed example turn, potentially carrying a reference.
        max_chars: Maximum length for the reference string.

    Returns:
        Truncated reference string if available, otherwise None.

    """
    if example_turn.reference is None:
        return None
    text = truncate(example_turn.reference, max_chars)
    return text or None


def split_reference_snippets(reference: str) -> list[str]:
    """Split a reference string into its expected snippets.

    Snippets are written ``" | "``-separated in the datasets; the spaces keep
    a bare ``|`` inside prose from splitting a snippet.

    Args:
        reference: Reference string containing one or more snippets.

    Returns:
        List of non-empty, stripped snippet strings.

    """
    return [snippet.strip() for snippet in reference.split(" | ") if snippet.strip()]


async def call_judge_llm_structured[T: BaseModel](
    *,
    prompt: str,
    model: str,
    response_model: type[T],
) -> T:
    """Call the judge LLM and parse its response into a structured model.

    Uses the chat model's native structured-output support (Gemini's
    ``json_schema`` mode, the library default) instead of prompting for JSON
    and hand-parsing/validating the response: the provider enforces the
    schema, so there is no markdown fence to strip and no ad hoc payload
    validation to write -- a malformed response raises here rather than
    silently returning invalid data.

    Args:
        prompt: Prompt text to send to the judge.
        model: Model name to use for the judge.
        response_model: Pydantic model describing the expected response shape.

    Returns:
        A validated instance of `response_model`.

    Raises:
        Exception: Whatever the judge client raises (network, quota, schema
            validation); callers convert it into a scored judge failure.

    """
    llm = _get_judge_llm(model)
    structured_llm = llm.with_structured_output(response_model)
    result = await structured_llm.ainvoke(prompt)
    # with_structured_output(response_model) (no include_raw) always returns
    # an instance of response_model at runtime; its declared return type is
    # the broader `dict | BaseModel` shared by every schema form the method
    # accepts (a plain dict, a TypedDict, or a Pydantic model).
    return cast("T", result)


@cache
def _get_judge_llm(model: str) -> BaseChatModel:
    """Lazily initialize and return the shared LangChain judge model.

    A single client is reused across every evaluator that calls an LLM judge
    (rubric grading, unbacked-success-claim adjudication, ...), keyed by
    model name so a config change between runs picks up a fresh client
    rather than reusing a stale one. ``ChatGoogleGenerativeAI(...)`` is a
    synchronous constructor, so caching needs no lock: `functools.cache` is
    a single-threaded, GIL-protected dict lookup, and this module has no
    thread pool crossing it.

    Args:
        model: Model name to use for the judge.

    Returns:
        LangChain chat model instance.

    """
    return ChatGoogleGenerativeAI(
        model=model,
        temperature=0,
    )


def build_gemini_retrying(ragas_cfg: RagasConfig) -> AsyncRetrying:
    """Build the retry policy applied to every Ragas metric call.

    The wait is randomized so that the concurrent cases that were all refused
    by the same Gemini overload do not retry in lockstep and trip it again.

    Args:
        ragas_cfg: Ragas configuration with the retry settings.

    Returns:
        A template policy. Callers use a copy per call, since one
        ``AsyncRetrying`` holds the state of the call it is running.

    """
    return AsyncRetrying(
        retry=retry_if_exception(_is_transient_gemini_error),
        stop=stop_after_attempt(ragas_cfg.retry_attempts),
        wait=wait_random_exponential(
            multiplier=ragas_cfg.retry_backoff_s,
            max=ragas_cfg.retry_backoff_max_s,
        ),
        before_sleep=before_sleep_log(logger, logging.WARNING),
        reraise=True,
    )


def _is_transient_gemini_error(exc: BaseException) -> bool:
    """Report whether an exception chain contains a retryable Gemini error.

    Instructor wraps the SDK's error in its own retry exception, so the chain
    is walked through ``__cause__`` and ``__context__`` rather than checking
    only the outermost exception.

    Args:
        exc: The exception raised by a metric call.

    Returns:
        True when some exception in the chain is a Gemini ``APIError`` whose
        status code is in ``_TRANSIENT_STATUS_CODES``.

    """
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if (
            isinstance(current, genai_errors.APIError)
            and current.code in _TRANSIENT_STATUS_CODES
        ):
            return True
        current = current.__cause__ or current.__context__
    return False
