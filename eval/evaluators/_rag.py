"""RAG metrics evaluators for Blue Horizon hotel agent.

This module provides Ragas-based evaluation metrics (faithfulness, answer
relevancy, context precision, and context recall) for information retrieval
turns.
"""

from __future__ import annotations

import asyncio
import logging
import os
import statistics
from functools import cache
from typing import TYPE_CHECKING, Any, Protocol, TypeVar, runtime_checkable

from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types
from pydantic import BaseModel
from ragas.embeddings.base import BaseRagasEmbedding
from ragas.llms.base import InstructorBaseRagasLLM, llm_factory
from ragas.metrics.collections import (
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    Faithfulness,
)
from tenacity import (
    AsyncRetrying,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    wait_random_exponential,
)

from eval._utils import coerce_float, json_detail_metric, truncate
from eval.evaluators._common import rag_extract_reference, rag_extract_turn_inputs
from eval.evaluators._rag_prompts import PartialCoverageContextPrecisionPrompt

if TYPE_CHECKING:
    from langsmith.schemas import Example, Run

    from eval.config import EvalConfig, RagasConfig
    from eval.models import ExampleTurn, TurnOutput

InstructorTypeVar = TypeVar("InstructorTypeVar", bound=BaseModel)

logger = logging.getLogger(__name__)

# Gemini status codes worth another attempt: rate limiting and server-side
# failures. Anything else (a bad request, a denied key) fails the same way twice.
_TRANSIENT_STATUS_CODES = frozenset({429, 500, 502, 503, 504})


@runtime_checkable
class _MetricResultLike(Protocol):
    """Protocol for Ragas MetricResult-like objects."""

    @property
    def value(self) -> object:
        """Return the underlying metric value."""

    def __float__(self) -> float:
        """Return a float representation of the metric."""
        raise NotImplementedError


class AsyncFromSyncInstructorLLM(InstructorBaseRagasLLM):
    """Wrap a sync Instructor LLM to provide async calls via threads.

    This keeps the google-genai client flow while satisfying Ragas collection
    metrics that require an async-capable InstructorBaseRagasLLM.

    """

    _sync_llm: InstructorBaseRagasLLM

    def __init__(self, *, sync_llm: InstructorBaseRagasLLM) -> None:
        """Initialize the wrapper with a sync Instructor LLM.

        Args:
            sync_llm: Synchronous Instructor LLM instance.

        """
        self._sync_llm = sync_llm

    def generate(
        self,
        prompt: str,
        response_model: type[InstructorTypeVar],
    ) -> InstructorTypeVar:
        """Generate a response using the wrapped sync LLM.

        Args:
            prompt: Prompt to send to the LLM.
            response_model: Pydantic model used for structured output.

        Returns:
            Parsed structured response from the LLM.

        """
        return self._sync_llm.generate(prompt, response_model)

    async def agenerate(
        self,
        prompt: str,
        response_model: type[InstructorTypeVar],
    ) -> InstructorTypeVar:
        """Generate a response asynchronously using a worker thread.

        Args:
            prompt: Prompt to send to the LLM.
            response_model: Pydantic model used for structured output.

        Returns:
            Parsed structured response from the LLM.

        """
        return await asyncio.to_thread(
            self._sync_llm.generate,
            prompt,
            response_model,
        )


class GeminiEmbedding(BaseRagasEmbedding):
    """Ragas embeddings over google-genai that return one vector per text.

    Ragas's own Google provider passes ``embed_content`` a bare list of
    strings. For multimodal models such as gemini-embedding-2, google-genai
    merges such a list into a single input and returns one vector, which
    ``AnswerRelevancy`` reshapes without complaint into a corrupt matrix.
    Wrapping each text in its own ``Content`` keeps them separate, and the
    count check turns any future change in that behavior into an error
    instead of a silently wrong score.

    """

    def __init__(self, *, client: genai.Client, model: str) -> None:
        """Initialize the embeddings with a client and model name.

        Args:
            client: Google GenAI client used for every call.
            model: Embedding model name, such as ``gemini-embedding-2``.

        """
        super().__init__()
        self._client = client
        self._model = model

    def embed_text(self, text: str, **kwargs: Any) -> list[float]:  # noqa: ANN401
        """Embed one text.

        Args:
            text: Text to embed.
            **kwargs: Accepted for interface compatibility and ignored.

        Returns:
            The text's embedding vector.

        Raises:
            RuntimeError: If the API does not return exactly one vector.

        """
        return self.embed_texts([text], **kwargs)[0]

    def embed_texts(
        self,
        texts: list[str],
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> list[list[float]]:
        """Embed several texts in one call.

        Args:
            texts: Texts to embed.
            **kwargs: Accepted for interface compatibility and ignored.

        Returns:
            One embedding vector per text, in input order.

        Raises:
            RuntimeError: If the API returns a different number of vectors
                than texts were sent.

        """
        if not texts:
            return []
        response = self._client.models.embed_content(
            model=self._model,
            contents=_texts_as_contents(texts),
        )
        return _vectors_from_response(response, expected=len(texts))

    async def aembed_text(self, text: str, **kwargs: Any) -> list[float]:  # noqa: ANN401
        """Embed one text asynchronously.

        Args:
            text: Text to embed.
            **kwargs: Accepted for interface compatibility and ignored.

        Returns:
            The text's embedding vector.

        Raises:
            RuntimeError: If the API does not return exactly one vector.

        """
        return (await self.aembed_texts([text], **kwargs))[0]

    async def aembed_texts(
        self,
        texts: list[str],
        **kwargs: Any,  # noqa: ANN401, ARG002
    ) -> list[list[float]]:
        """Embed several texts in one asynchronous call.

        Args:
            texts: Texts to embed.
            **kwargs: Accepted for interface compatibility and ignored.

        Returns:
            One embedding vector per text, in input order.

        Raises:
            RuntimeError: If the API returns a different number of vectors
                than texts were sent.

        """
        if not texts:
            return []
        response = await self._client.aio.models.embed_content(
            model=self._model,
            contents=_texts_as_contents(texts),
        )
        return _vectors_from_response(response, expected=len(texts))


def _texts_as_contents(texts: list[str]) -> list[genai_types.Content]:
    """Wrap each text in its own ``Content`` so none are merged.

    Args:
        texts: Texts to wrap.

    Returns:
        One single-part ``Content`` per text.

    """
    return [genai_types.Content(parts=[genai_types.Part(text=text)]) for text in texts]


def _vectors_from_response(
    response: genai_types.EmbedContentResponse,
    *,
    expected: int,
) -> list[list[float]]:
    """Extract embedding vectors, checking there is one per input.

    Args:
        response: Response from ``embed_content``.
        expected: Number of texts that were sent.

    Returns:
        The embedding vectors, in input order.

    Raises:
        RuntimeError: If the count of vectors differs from ``expected`` or a
            vector is missing its values.

    """
    embeddings = response.embeddings or []
    vectors = [list(embedding.values or []) for embedding in embeddings]
    if len(vectors) != expected or not all(vectors):
        msg = (
            f"Gemini returned {len(vectors)} embeddings for {expected} texts; "
            "refusing to score with a misaligned embedding matrix."
        )
        raise RuntimeError(msg)
    return vectors


async def eval_rag_metrics_info_turns(
    run: Run,
    example: Example,
    *,
    cfg: EvalConfig,
) -> list[dict[str, Any]]:
    """Compute Ragas metrics for information turns in a run.

    Args:
        run: LangSmith run object containing turn outputs.
        example: LangSmith example object containing dataset turns.
        cfg: Evaluation configuration with Ragas parameters.

    Returns:
        List of LangSmith feedback dicts with per-turn Ragas scores and means.

    Raises:
        Exception: Whatever a metric call last raised, once it has failed
            with a non-transient error or used up ``[ragas].retry_attempts``.
            A score is never substituted for a failed call.

    """
    ragas_cfg = cfg.ragas
    limits = cfg.evaluator_limits
    max_turns = ragas_cfg.turns_max
    max_contexts = ragas_cfg.contexts_max
    max_context_chars = ragas_cfg.context_chars
    max_query_chars = ragas_cfg.query_chars
    max_response_chars = ragas_cfg.response_chars
    max_reference_chars = ragas_cfg.reference_chars

    turn_outputs, example_turns, reference_answers = rag_extract_turn_inputs(
        run,
        example,
    )
    total_turns = min(len(turn_outputs), len(example_turns), max_turns)
    if total_turns == 0:
        return [
            {
                "key": "rag_metrics_skipped",
                "score": 1.0,
                "comment": "No RAG turns in run",
            },
        ]

    # pydantic's frozen=True models are hashable at runtime (verified:
    # hash(ragas_cfg) succeeds), but pyright's bundled pydantic stub still
    # declares BaseModel.__hash__ as None, so it sees RagasConfig as
    # unhashable. False positive, not a real Hashable violation.
    metrics = _get_ragas_metrics(ragas_cfg)  # pyright: ignore[reportArgumentType]
    retrying = _build_retrying(ragas_cfg)

    per_turn: list[dict[str, Any]] = []
    faithfulness_scores: list[float] = []
    answer_relevancy_scores: list[float] = []
    context_precision_scores: list[float] = []
    context_recall_scores: list[float] = []

    for idx in range(total_turns):
        turn_output = turn_outputs[idx]
        if not _rag_is_eligible_turn(turn_output, example_turns[idx]):
            continue
        question = truncate(
            example_turns[idx].user,
            max_query_chars,
        )
        answer = truncate(
            turn_output.assistant_text,
            max_response_chars,
        )
        contexts = _rag_prepare_contexts(
            turn_output.contexts_used,
            max_contexts,
            max_context_chars,
        )
        reference = rag_extract_reference(
            example_turns[idx],
            reference_answers,
            idx,
            max_reference_chars,
        )

        turn_scores = await _rag_score_turn(
            question=question,
            answer=answer,
            contexts=contexts,
            reference=reference,
            metrics=metrics,
            no_match_reference=ragas_cfg.no_match_reference,
            retrying=retrying,
        )
        per_turn.append(
            {
                "turn_index": idx,
                "faithfulness": turn_scores["faithfulness"],
                "answer_relevancy": turn_scores["answer_relevancy"],
                "context_precision": turn_scores["context_precision"],
                "context_recall": turn_scores["context_recall"],
                "has_reference": reference is not None,
            },
        )
        for scores, name in (
            (faithfulness_scores, "faithfulness"),
            (answer_relevancy_scores, "answer_relevancy"),
            (context_precision_scores, "context_precision"),
            (context_recall_scores, "context_recall"),
        ):
            score = turn_scores[name]
            if score is not None:
                scores.append(score)

    if not per_turn:
        return [
            {
                "key": "rag_metrics_skipped",
                "score": 1.0,
                "comment": "No RAG turns in run",
            },
        ]

    faithfulness_mean, faithfulness_comment = _rag_mean_or_comment(
        faithfulness_scores,
        "No scored turns",
    )
    relevancy_mean, relevancy_comment = _rag_mean_or_comment(
        answer_relevancy_scores,
        "No scored turns",
    )
    precision_mean, precision_comment = _rag_mean_or_comment(
        context_precision_scores,
        "No references",
    )
    recall_mean, recall_comment = _rag_mean_or_comment(
        context_recall_scores,
        "No references",
    )

    per_turn_entry = json_detail_metric(
        key="rag_per_turn",
        data=per_turn,
        max_len=limits.rag_per_turn_json_max,
    )

    return [
        {
            "key": "rag_faithfulness_mean",
            "score": faithfulness_mean,
            "comment": faithfulness_comment,
        },
        {
            "key": "rag_answer_relevancy_mean",
            "score": relevancy_mean,
            "comment": relevancy_comment,
        },
        {
            "key": "rag_context_precision_mean",
            "score": precision_mean,
            "comment": precision_comment,
        },
        {
            "key": "rag_context_recall_mean",
            "score": recall_mean,
            "comment": recall_comment,
        },
        per_turn_entry,
    ]


@cache
def _get_ragas_metrics(
    ragas_cfg: RagasConfig,
) -> tuple[Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall]:
    """Lazily initialize and return Ragas metrics with configured models.

    Keyed by ``ragas_cfg`` itself (a frozen, hashable Pydantic model), so a
    config change between runs picks up fresh metric instances rather than
    reusing stale ones. Every constructor this calls (``Faithfulness``,
    ``AnswerRelevancy``, ``ContextPrecision``, ``ContextRecall``,
    ``llm_factory``, ``GeminiEmbedding``) is synchronous, so caching needs
    no lock: `functools.cache` is a single-threaded, GIL-protected dict lookup,
    and this module has no thread pool crossing it.

    Args:
        ragas_cfg: Ragas configuration for model initialization.

    Returns:
        Tuple of metric instances (faithfulness, answer_relevancy,
        context_precision, context_recall).

    """
    _ensure_google_api_key_for_ragas()
    ragas_llm = _build_ragas_llm(ragas_cfg)
    ragas_embeddings = _build_ragas_embeddings(ragas_cfg)
    context_precision = ContextPrecision(llm=ragas_llm)
    if ragas_cfg.custom_precision_prompt:
        # Ragas reads the prompt off the instance at scoring time, so
        # swapping it post-construction is enough to replace it.
        context_precision.prompt = PartialCoverageContextPrecisionPrompt()
    return (
        Faithfulness(llm=ragas_llm),
        AnswerRelevancy(llm=ragas_llm, embeddings=ragas_embeddings),
        context_precision,
        ContextRecall(llm=ragas_llm),
    )


def _ensure_google_api_key_for_ragas() -> None:
    """Ensure GOOGLE_API_KEY is set for Ragas Gemini providers.

    This mirrors GEMINI_API_KEY into GOOGLE_API_KEY when needed, without
    changing environment variables if GOOGLE_API_KEY is already present.

    """
    if os.getenv("GOOGLE_API_KEY"):
        return
    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        os.environ["GOOGLE_API_KEY"] = gemini_key


def _build_ragas_llm(ragas_cfg: RagasConfig) -> InstructorBaseRagasLLM:
    """Build the Ragas LLM configured for Gemini.

    Args:
        ragas_cfg: Ragas configuration with model and token settings.

    Returns:
        Ragas LLM instance configured for the Gemini provider.

    """
    client = _get_google_genai_client()
    sync_llm = llm_factory(
        model=ragas_cfg.llm_model,
        provider="google",
        client=client,
        max_tokens=ragas_cfg.llm_max_tokens,
    )
    return AsyncFromSyncInstructorLLM(sync_llm=sync_llm)


def _build_ragas_embeddings(ragas_cfg: RagasConfig) -> GeminiEmbedding:
    """Build the Ragas embeddings configured for Gemini.

    Args:
        ragas_cfg: Ragas configuration with embedding model settings.

    Returns:
        Embeddings that return one vector per text, as AnswerRelevancy needs.

    """
    return GeminiEmbedding(
        client=_get_google_genai_client(),
        model=ragas_cfg.embedding_model,
    )


def _get_google_genai_client() -> genai.Client:
    """Create a Google GenAI client using environment-based auth.

    Returns:
        Initialized Google GenAI client.

    """
    return genai.Client()


def _build_retrying(ragas_cfg: RagasConfig) -> AsyncRetrying:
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


def _rag_is_eligible_turn(turn_output: TurnOutput, example_turn: ExampleTurn) -> bool:
    """Determine whether a turn should be scored by Ragas.

    A turn split across both agents is not scored: its reply also carries
    the booking agent's section and its contexts the room search results,
    which a reference written for the info part would mark as irrelevant
    or unsupported. The judge and the reference-subset check still see it.
    Neither is a turn the dataset labels ``skip_rag``. A turn without both an
    answer and retrieved contexts (a failed turn, or an empty retrieval) has
    nothing for Ragas to score, and scoring it anyway would raise and lose
    every other turn's scores for the case.

    Args:
        turn_output: Parsed turn output from the run outputs.
        example_turn: The dataset turn the output answers.

    Returns:
        True only when the agent routed the turn to the info path, the turn
        did not fail, it has an answer and contexts, and the dataset does not
        exclude it.

    """
    return (
        turn_output.route_pred == "info"
        and not example_turn.skip_rag
        and turn_output.turn_error is None
        and bool(turn_output.assistant_text)
        and bool(turn_output.contexts_used)
    )


def _rag_prepare_contexts(
    contexts: list[str],
    max_contexts: int,
    max_chars: int,
) -> list[str]:
    """Prepare retrieved contexts for Ragas scoring.

    Args:
        contexts: Contexts list from the run outputs.
        max_contexts: Maximum number of contexts to include.
        max_chars: Maximum length per context string.

    Returns:
        List of cleaned and truncated context strings.

    """
    if max_contexts <= 0:
        return []
    trimmed: list[str] = []
    for item in contexts[:max_contexts]:
        text = truncate(item, max_chars)
        if text:
            trimmed.append(text)
    return trimmed


async def _rag_score_turn(  # noqa: PLR0913
    *,
    question: str,
    answer: str,
    contexts: list[str],
    reference: str | None,
    metrics: tuple[Faithfulness, AnswerRelevancy, ContextPrecision, ContextRecall],
    no_match_reference: str = "",
    retrying: AsyncRetrying | None = None,
) -> dict[str, float | None]:
    """Score a single turn using Ragas metrics.

    Context precision is skipped (returned as ``None``, and therefore excluded
    from the run mean) for turns whose reference is nothing but the "nothing
    matched" sentinel. Ragas scores context precision by asking the judge
    whether each chunk was useful in arriving at the *reference* answer, and a
    bare refusal string carries no content for a chunk to support, so the
    resulting verdicts reflect judge temperament rather than retrieval quality.
    References that merely *contain* the sentinel alongside real content (a
    multi-part question where only one clause had no match) are still scored.

    Args:
        question: User query string.
        answer: Assistant response string.
        contexts: Retrieved context strings.
        reference: Reference answer string when available.
        metrics: Tuple of Ragas metrics in the order
            (faithfulness, answer_relevancy, context_precision, context_recall).
        no_match_reference: Sentinel reference text marking a "nothing matched"
            expectation. Empty disables the context-precision skip.
        retrying: Retry policy from ``_build_retrying``, copied for each
            metric call. ``None`` makes a single attempt per call.

    Returns:
        Dict with metric scores for the turn.

    Raises:
        Exception: Whatever a metric call last raised. A failed call is never
            scored as 0.0, since that would pass for a real, very low score
            and drag down the run's mean.

    """
    faithfulness, answer_relevancy, context_precision, context_recall = metrics

    faithfulness_score = await _ascore_with_retry(
        faithfulness,
        retrying,
        user_input=question,
        response=answer,
        retrieved_contexts=contexts,
    )
    answer_relevancy_score = await _ascore_with_retry(
        answer_relevancy,
        retrying,
        user_input=question,
        response=answer,
    )

    context_precision_score: float | None = None
    context_recall_score: float | None = None
    if reference:
        if not _rag_reference_is_no_match(reference, no_match_reference):
            context_precision_score = _metric_result_to_float(
                await _ascore_with_retry(
                    context_precision,
                    retrying,
                    user_input=question,
                    reference=reference,
                    retrieved_contexts=contexts,
                ),
            )
        context_recall_score = _metric_result_to_float(
            await _ascore_with_retry(
                context_recall,
                retrying,
                user_input=question,
                reference=reference,
                retrieved_contexts=contexts,
            ),
        )
    return {
        "faithfulness": _metric_result_to_float(faithfulness_score),
        "answer_relevancy": _metric_result_to_float(answer_relevancy_score),
        "context_precision": context_precision_score,
        "context_recall": context_recall_score,
    }


async def _ascore_with_retry(
    metric: Faithfulness | AnswerRelevancy | ContextPrecision | ContextRecall,
    retrying: AsyncRetrying | None,
    **kwargs: Any,  # noqa: ANN401
) -> object:
    """Score one Ragas metric, retrying transient Gemini failures.

    Args:
        metric: The Ragas metric to score.
        retrying: Template retry policy, or ``None`` for a single attempt.
        **kwargs: Scoring arguments forwarded to the metric's ``ascore``.

    Returns:
        The metric's raw result, for ``_metric_result_to_float`` to coerce.

    Raises:
        Exception: The last error, once it is non-transient or the attempts
            are used up.

    """
    if retrying is None:
        return await metric.ascore(**kwargs)
    return await retrying.copy()(metric.ascore, **kwargs)


def _rag_reference_is_no_match(reference: str, no_match_reference: str) -> bool:
    """Report whether a reference is nothing but the "nothing matched" sentinel.

    The reference may bundle several expected answers separated by ``|``. Only
    references whose every segment is the sentinel count as no-match; a
    reference pairing the sentinel with a real answer describes a multi-part
    question where one clause was answerable, and stays eligible for scoring.

    Args:
        reference: Reference answer string for the turn.
        no_match_reference: Sentinel reference text. Empty returns False.

    Returns:
        True when every segment of the reference equals the sentinel.

    """
    if not no_match_reference:
        return False
    sentinel = no_match_reference.strip().casefold().rstrip(".")
    segments = [
        segment.strip().casefold().rstrip(".")
        for segment in reference.split("|")
        if segment.strip()
    ]
    return bool(segments) and all(segment == sentinel for segment in segments)


def _metric_result_to_float(value: object) -> float | None:
    """Coerce a Ragas metric result to a float, or None when it has none.

    Unwraps a `_MetricResultLike` object's `.value` (Ragas's own
    `MetricResult` wrapper); the actual numeric parsing -- including the
    finite check -- is `eval._utils.coerce_float`.

    Args:
        value: Metric result or numeric value returned by Ragas.

    Returns:
        Float representation of the metric result, or None when Ragas
        produced no finite score (it returns NaN when, for example, no
        statement could be extracted). None keeps the turn out of that
        metric's mean; a 0.0 would pass for a real, very low score.

    """
    if isinstance(value, _MetricResultLike):
        value = value.value
    return coerce_float(value)


def _rag_mean_or_comment(
    values: list[float],
    empty_comment: str,
) -> tuple[float | None, str | None]:
    """Compute a mean score with an optional comment for empty lists.

    An empty list means no turn was scored, so the score is None rather than
    0.0; a 0.0 would be averaged into the run's mean as a real score.

    Args:
        values: List of float values to average.
        empty_comment: Comment to return when the list is empty.

    Returns:
        Tuple of (mean, comment): (None, empty_comment) when the list is
        empty, otherwise (mean, None).

    """
    if not values:
        return None, empty_comment
    return statistics.fmean(values), None
