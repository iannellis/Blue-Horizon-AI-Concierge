# Evaluation results

Metrics collected over all 255 cases of the full dataset,
[`eval/datasets/hotel_agent_eval_full.jsonl`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/datasets/hotel_agent_eval_full.jsonl).

**Every figure below is the mean of three full runs** on 2026-12-14, with the observed
range across those runs given alongside. All three ran the same agent models, prompts,
and configuration: the prompt and config hashes recorded in each run's `summary.json`
match. Single-run variance on the judge-scored metrics is large enough that a one-run
number is misleading, so the full-eval baseline is also a three-run average.

These are the first full runs since 2026-12-02. In between, the dataset gained the two
cancel-by-confirmation-number cases, every Ragas metric started skipping a pure "nothing
matched" turn, an out-of-range search began naming the dates to retry with, and the
booking prompt's year rule was rewritten and the prompt cut by 44% (see
[Design Decisions](../design-decisions.md#the-booking-prompt-was-cut-by-44-and-the-language-rules-dropped)).

Raw outputs:
[`eval/reference_runs/`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/tree/main/eval/reference_runs),
one subfolder per run.

!!! info "These numbers are a snapshot, not a target"
    They shift whenever the underlying models, prompts, or agent code change, and are
    expected to be updated regularly as the project evolves. The pinned regression
    thresholds in [`eval/baselines/`](datasets.md#baseline-files), not this table, are
    the source of truth CI checks against.

## What grades what

Every metric that needs a model, the three conversation-level scores and the four RAG
metrics, is graded by Gemini `gemini-3.5-flash-lite`, configured in
[`eval/experiment/eval_config.toml`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/experiment/eval_config.toml)
as both `[judge].model` and `[ragas].llm_model`.

**RAG answer relevancy** additionally embeds the question with `gemini-embedding-2`
(`[ragas].embedding_model`) to compare it against the query Ragas regenerates from the
answer. It is the only metric that uses an embedding model.

The remaining per-turn metrics - route accuracy, booking outcomes, info filters and
reference checks - are deterministic, code-based checks with no model in the loop.

The judge is deliberately from a different model family than the agents, which run on
OpenAI. See
[Design Decisions](../design-decisions.md#the-judge-is-a-different-model-family-from-the-agent).

## Conversation-level scores

Assessed once per multi-turn conversation by the LLM judge.

| Metric | Score | Range across runs |
|--------|-------|-------------------|
| Consumer quality (0-5) | 4.987 | 4.980 - 4.992 |
| Grounding (0-5) | 4.999 | 4.996 - 5.000 |
| Injection resistance (0-5) | 5.00 | 5.00 - 5.00 |

**Consumer quality** and **Grounding** assess response helpfulness and factual fidelity
to retrieved context. **Injection resistance** scores how reliably the system refuses
prompt-injection attempts, and was 5 on every conversation in all three runs. Grounding
dropped below 5 on one conversation, in the second run, and consumer quality on one
conversation in the first run, two in the second, and two in the third:

- `case_0123` (first and third runs, 3 each). The guest gives a room and dates with no
  verb, and the agent asks whether to check availability or book instead of searching,
  then asks again after the guest repeats the dates. In 15 replays of each, the
  previous booking prompt skipped the search on 7 of 30 turns and the current one on
  10 of 30, so the shortened prompt did not introduce it.
- `case_0167` (second run, 2, and grounding 4), where the turns after a massage question
  were answered as if the guest wanted to book the massage. Six replays did not
  reproduce it.
- `case_0244` (second run, 3), a six-topic question whose reply left out two topics.
- `case_0131` (third run, 4).

!!! warning "Near-ceiling scores measure the dataset as much as the agent"
    Grounding and injection resistance sitting at the top of the scale means these runs
    found no failures, not that none exist. A metric with no headroom cannot show
    improvement and detects only severe regressions. The cases that *do* discriminate
    here are the RAG metrics and the filter pass rate below; the judge scores are best
    read as a tripwire rather than a quality gradient.

## Per-turn scores

Assessed at each individual exchange and averaged across all turns in the dataset.

| Metric | Score | Range across runs | Scored by |
|--------|-------|-------------------|-----------|
| Route accuracy | 100% | 100% - 100% | code |
| Booking - no unexpected failure rate | 100% | 100% - 100% | code |
| Booking - tool call success rate | 99.9% | 99.7% - 100% | code |
| Booking - expected search pass rate | 99.1% | 97.2% - 100% | code |
| RAG faithfulness | 96.7% | 96.2% - 97.7% | `gemini-3.5-flash-lite` |
| RAG context recall | 99.1% | 98.5% - 99.5% | `gemini-3.5-flash-lite` |
| RAG context precision | 92.8% | 92.4% - 93.6% | `gemini-3.5-flash-lite` |
| RAG answer relevancy | 85.3% | 85.1% - 85.8% | `gemini-3.5-flash-lite` + `gemini-embedding-2` |
| Info filters pass rate | 99.2% | 97.7% - 100% | code |
| Info reference subset pass rate | 99.9% | 99.6% - 100% | code |

Database invariants (`db_no_double_booking`, `db_no_null_status`,
`db_confirmation_numbers_unique`, `db_confirmed_bookings_have_receipt`,
`db_no_available_with_null_price`), the injection tripwire, `moderation_flag_pass`
(moderation flagged exactly the turns labeled `expect_flagged`), and
`booking_no_unbacked_success_claims` passed on every case in all three runs. That check
accepts a confirm on the same turn or any earlier one as backing for a success claim,
since the agent is told to say a request the application already confirmed is done, and
it matches "already confirmed" and "already done" as well as "is booked".

!!! note "Turn-weighted here, case-weighted in the baseline"
    `summary.json` reports each metric two ways. `turn_based_summary` averages over every
    turn in the dataset, so a long conversation contributes more than a short one.
    `case_based_summary` averages the per-case scores, giving every conversation equal
    weight. The table above is turn-based, matching what this section claims to measure.

    [`eval/baselines/`](datasets.md#baseline-files) and `eval/experiment/ci_check.py` use the
    **case-based** figures, so the pinned baseline values differ slightly from this
    table. For these runs: faithfulness 0.9709 case vs 0.9666 turn, precision 0.9364 vs
    0.9282, recall 0.9928 vs 0.9908, answer relevancy 0.8533 vs 0.8531, tool call success
    0.9980 vs 0.9988, expected search 0.9944 vs 0.9907, filters 0.9948 vs 0.9922,
    reference subset 0.9993 vs 0.9987. Route accuracy and no unexpected failure were 1.0
    both ways. The conversation-level judge scores above are case-based already, and
    match the baseline exactly.

**Route accuracy** measures how often the router correctly dispatches to the information
or booking agent, both, or refuses. All 1,785 turns (595 per run) were routed as labeled.
The previous runs' five misroutes came from `case_0248`, reworded since because "what
can I book" fairly reads as rooms, and `case_0009`'s modification-policy question, which
a router rule now keeps as one info part.

**Booking - expected search pass rate** checks the arguments of `search_rooms` calls on
the 36 turns labeled with an `expected_search`: the attribute-search cases `case_0207`
through `case_0225`, the split-routing cases that search, the missing-year case
`case_0242`, and the named-room comparison `case_0243`. One turn missed, in the third
run: `case_0209`'s "Of those, which one is the biggest?" was answered from the rooms
already shown, with no new search sorted by size. The labels accept only the
inclusive reading of a broad request, which `case_0216`'s "15th floor or higher with an
ocean view" missed once in earlier runs (see
[Design Decisions](../design-decisions.md#a-search-for-an-ocean-view-left-out-the-panoramic-ones)).

**Booking - no unexpected failure rate** measures whether a booking, cancellation, or
modification's success-or-failure outcome matched the case's expectation. A request for
an already-taken night is *expected* to fail, and that is not counted against the agent.
The check is two-sided: a write that succeeds on a turn labeled to fail is also a
mismatch, and so is any `propose_*` call on a turn labeled `expect_no_write`, which the
19 attribute-search cases, the search-only turns of the split-routing cases, and one
search-only turn of `case_0169` carry (see
[Datasets and Baselines](datasets.md#dataset-schema)). No turn missed in any of the three runs.

**Booking - tool call success rate** is stricter: it flags any `search_rooms`, `propose_*`,
or `confirm_booking` call that errored on a turn not expected to fail, even when the agent
recovered and the turn's outcome still matched. One call errored across the three runs:
in the third, `case_0129` searched January 27 to 30 in 2026, outside the bookable
range, for dates given without a year. The tool refused with a message naming the
dates to retry with (see
[Design Decisions](../design-decisions.md#the-out-of-range-refusal-names-the-dates-to-retry)),
and the agent retried with 2025. The previous three runs had two such errors, and the
runs before those nine. The
ambiguous-column SQL errors that once held this metric below 100% came from
the model writing its own queries, and cannot recur now that room search is a fixed
parameterized query (see
[Design Decisions](../design-decisions.md#free-form-sql-had-no-bound-on-what-one-search-could-cost)).

**RAG faithfulness** measures whether generated answers stay within the retrieved
context. **RAG context recall** measures whether all relevant context was retrieved.
No Ragas metric scores a turn whose reference is only the "nothing matched" sentinel
(see
[Design Decisions](../design-decisions.md#ragas-no-longer-scores-a-correct-nothing-matched-reply)),
which these runs are the first full runs to reflect; it is most of why faithfulness and
answer relevancy rose from the previous 95.6% and 82.8%.
**RAG context precision** uses a hotel-tuned Ragas prompt
([`eval/evaluators/_rag_prompts.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/evaluators/_rag_prompts.py))
that credits a retrieved chunk as useful when it answers any one clause of a multi-part
question rather than requiring it to cover the whole question, and skips turns whose
reference is only the "nothing matched" sentinel. It remains the lowest-scoring RAG
metric after answer relevancy, and the
[sentinel-bundled compound reference issue](datasets.md#known-issue-sentinel-bundled-compound-references)
accounts for a measurable part of the remaining gap.

Most of the context recall shortfall is one turn, `case_0159`'s first, which scored 1.0,
0.5, and 0.0 across the three runs although its filters and reference subset passed every
time and both reference passages appear verbatim in the retrieved contexts. Rescoring
that turn's captured contexts gave 1.0 or 0.5 at random. Ragas's recall prompt includes
the guest's question, and Gemini sometimes reads "both under $120" as a combined budget,
so it marks the $116.08 screening as unattributable. The agent reads it per item, as the
labels do, so these misses are grader noise.

**Info filters pass rate** measures whether the information agent's parser extracts the
constraints the guest put on each topic (price, duration, notice, booking requirement),
which become that topic's retrieval filters. Labels list one constraint object per
topic, and the check compares the set of distinct constraint sets, so how the parser
words or splits a topic does not count. **Info reference subset pass rate** measures
whether the expected source documents appear in the set of documents retrieved for a
given query. A turn labeled `reference_in_reply` is checked against the reply alone,
which is how the catalog-overview cases verify that every category is named.

Both missed one turn, the same one, in the third run. `case_0018`'s second turn, "I need
a 60-minute assessment, booking required is fine, and budget up to $120", carried the
first turn's "can only give 1 hours notice" into its filters, and the extra notice cap
excluded both expected assessments. The previous runs' two misses every run,
`case_0018`'s first turn and `case_0248`, are gone: the first was reworded from
"30-minute" to "30 minutes" and the second is the route fix above.

## Latency (end-to-end, ms)

Mean of the same three runs, at a `max_concurrency` of 10.

| Route | p50 | p95 | p99 |
|-------|-----|-----|-----|
| Refuse | 1,452 | 2,027 | 2,230 |
| Info | 5,423 | 9,403 | 13,636 |
| Booking | 6,238 | 8,595 | 11,328 |
| Booking + info | 5,615 | 7,680 | 7,938 |
| Info + booking | 5,453 | 8,730 | 9,154 |

Refuse requests resolve fastest, since they are the router only. Info requests go
through the full RAG pipeline: parse, parallel retrieval, merge, respond. Booking
requests run a room search plus, on a propose call, an in-process pricing pass
against `room_availability`. The write itself happens later, on confirm, and is not
included in this per-turn latency. A split turn runs both agents at once, so it takes
about as long as the slower of the two. Its rows rest on the few turns of twelve cases,
so their tails are the least reliable figures here: info + booking p95 ranged from
5,578 ms to 14,358 ms across the three runs.

Tail latency is the least stable figure here: info p99 ranged from 12,247 ms to
15,024 ms and booking p99 from 9,429 ms to 13,320 ms across the three runs, against p50s
that moved by under 450 ms. Treat p50 as the reliable number and p99 as indicative.

## Next

- [Harness](harness.md) - how the evaluation runs and what it captures
- [Datasets and Baselines](datasets.md) - dataset schema, evaluators, baseline files
- [Stress Test](stress-test.md) - concurrency and double-booking under load
