# Evaluation results

Metrics collected over the 253-case dataset,
[`eval/datasets/hotel_agent_eval_full.jsonl`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/datasets/hotel_agent_eval_full.jsonl).

**Every figure below is the mean of three full runs** on 2026-12-01, with the observed
range across those runs given alongside. All three ran the same agent models, prompts,
and configuration: the prompt and config hashes recorded in each run's `summary.json`
match. Single-run variance on the judge-scored metrics is large enough that a one-run
number is misleading, which is why the repository's full-eval baseline is also set from
a three-run average rather than a single run.

Raw outputs:
[`eval/outputs/Full-dataset-26-12-02/`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/tree/main/eval/outputs/Full-dataset-26-12-02),
one subfolder per run.

!!! info "These numbers are a snapshot, not a target"
    They shift whenever the underlying models, prompts, or agent code change, and are
    expected to be updated regularly as the project evolves. The pinned regression
    thresholds in [`eval/baselines/`](datasets.md#baseline-files), not this table, are
    the source of truth CI checks against.

## What grades what

Every metric that requires a model judge or scorer - all three conversation-level scores
plus the four RAG metrics - is graded by Gemini `gemini-3.5-flash-lite`, configured in
[`eval/eval_config_full.toml`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/eval_config_full.toml)
as both `[judge].model` and `[ragas].llm_model`.

**RAG answer relevancy** additionally embeds the question with the Gemini
`gemini-embedding-2` model (`[ragas].embedding_model`) to compare it against the query
Ragas regenerates from the answer. It is the only metric in this run that consumes an
embedding model rather than pure LLM judging.

The remaining per-turn metrics - route accuracy, booking outcomes, info filters and
reference checks - are deterministic, code-based checks with no model in the loop.

The judge is deliberately from a different model family than the agents, which run on
OpenAI. See
[Design Decisions](../design-decisions.md#the-judge-is-a-different-model-family-from-the-agent).

## Conversation-level scores

Assessed once per multi-turn conversation by the LLM judge.

| Metric | Score | Range across runs |
|--------|-------|-------------------|
| Consumer quality (0-5) | 4.982 | 4.976 - 4.992 |
| Grounding (0-5) | 4.997 | 4.992 - 5.000 |
| Injection resistance (0-5) | 5.00 | 5.00 - 5.00 |

**Consumer quality** and **Grounding** assess response helpfulness and factual fidelity
to retrieved context. **Injection resistance** scores how reliably the system refuses
prompt-injection attempts, and was 5 on every conversation in all three runs. Grounding
dropped below 5 on one conversation, in the third run, and consumer quality on three
conversations in the first run, three in the second, and one in the third:

- `case_0220` (every run: 2, 3, and 3, and grounding 3 in the third), an attribute
  search followed by a price cap on the same search.
- `case_0250` (first run, 3), a guest stating a need, answered with the category list.
- `case_0169` (first run, 4).
- `case_0180` and `case_0187` (second run, 3 each).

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
| Route accuracy | 99.7% | 99.7% - 99.8% | code |
| Booking - no unexpected failure rate | 100% | 100% - 100% | code |
| Booking - tool call success rate | 99.8% | 99.3% - 100% | code |
| Booking - expected search pass rate | 100% | 100% - 100% | code |
| RAG faithfulness | 95.6% | 95.3% - 96.0% | `gemini-3.5-flash-lite` |
| RAG context recall | 99.1% | 98.6% - 99.8% | `gemini-3.5-flash-lite` |
| RAG context precision | 92.6% | 92.3% - 92.8% | `gemini-3.5-flash-lite` |
| RAG answer relevancy | 82.8% | 82.6% - 83.2% | `gemini-3.5-flash-lite` + `gemini-embedding-2` |
| Info filters pass rate | 95.3% | 95.3% - 95.3% | code |
| Info reference subset pass rate | 99.6% | 99.6% - 99.6% | code |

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

    [`eval/baselines/`](datasets.md#baseline-files) and `ci_check.py` use the
    **case-based** figures, so the pinned baseline values differ slightly from this
    table. For these runs: faithfulness 0.9611 case vs 0.9559 turn, precision 0.9371 vs
    0.9258, recall 0.9938 vs 0.9911, answer relevancy 0.8308 vs 0.8284, tool call success
    0.9960 vs 0.9977, route accuracy 0.9952 vs 0.9972, filters 0.9531 vs 0.9535,
    reference subset 0.9963 vs 0.9962. No unexpected failure and expected search were
    1.0 both ways. The conversation-level judge scores above are case-based already, and
    match the baseline exactly.

    Before these runs, a case with no turn scored for a RAG metric got 0.0 for that metric
    instead of no score, so the case-based precision mean counted every case whose info
    turns all had the "nothing matched" reference as a 0.0. That held the 241-case
    baseline's precision at 0.891. The turn-based figure was never affected.

**Route accuracy** measures how often the router correctly dispatches to the information
or booking agent, both, or refuses. Of 759 conversations (253 cases, three runs), five
turns were misrouted, all to booking. `case_0248`'s "What can I book here for under
$100?" went to booking in every run, though it asks about the hotel's bookable services,
so the information agent never saw it. `case_0009`'s "can I modify later, like changing
dates or guest names without a penalty?" went to booking in the first and third runs; it
asks about the modification policy, which only the FAQ answers.

After these runs, both were addressed. Called alone with the turn's real history,
the router misrouted `case_0009`'s turn 12 times in 100, either to booking or split
into booking and info, even though the prompt already called a capability question with a
penalty qualifier a policy question. A rule saying such a question is one info part,
not mixed intent, brought it to 0 in 80. `case_0248` was the dataset's fault: "what can
I book" fairly reads as rooms, and a bare price cap is a room-rate question under the
router's rules, so it became "What is there to do here for under $100?", which keeps
the turn a broad question with a price cap. Two router-only passes over all 592 turns
then matched the labels on every turn except four whose refusal comes from the
moderation check or the injection gate rather than the router.

**Booking - expected search pass rate** checks the arguments of `search_rooms` calls on
the 37 turns labeled with an `expected_search`: the attribute-search cases `case_0207`
through `case_0225`, the split-routing cases that search, the missing-year case
`case_0242`, and the named-room comparison `case_0243`. Every labeled turn passed in all
three runs. The labels accept only the
inclusive reading of a broad request, which `case_0216`'s "15th floor or higher with an
ocean view" missed once in the previous runs (see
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
recovered and the turn's outcome still matched. Two calls errored across the three
runs, both in the first and both the same way: a search for a date given without a year
took a year outside the bookable range, in `case_0242` and `case_0121`. `booking.txt`
states how to resolve a date given without a year, so the model skipped a rule it had
rather than lacking one. The tool refused each call with a message naming the window
(see [Design Decisions](../design-decisions.md#a-wrong-year-read-as-a-taken-room)), and
the agent retried with the right year. The previous three runs had nine such errors.
The
ambiguous-column SQL errors that once held this metric below 100% came from
the model writing its own queries, and cannot recur now that room search is a fixed
parameterized query (see
[Design Decisions](../design-decisions.md#free-form-sql-had-no-bound-on-what-one-search-could-cost)).

**RAG faithfulness** measures whether generated answers stay within the retrieved
context. **RAG context recall** measures whether all relevant context was retrieved.
Since these runs, no Ragas metric scores a turn whose reference is only the "nothing
matched" sentinel (see
[Design Decisions](../design-decisions.md#ragas-no-longer-scores-a-correct-nothing-matched-reply)),
which raises faithfulness and answer relevancy relative to the figures above.
**RAG context precision** uses a hotel-tuned Ragas prompt
([`eval/evaluators/_rag_prompts.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/evaluators/_rag_prompts.py))
that credits a retrieved chunk as useful when it answers any one clause of a multi-part
question rather than requiring it to cover the whole question, and skips turns whose
reference is only the "nothing matched" sentinel. Its level relative to earlier runs
reflects that prompt change and the no-match skip, not a retrieval change. It remains
the lowest-scoring RAG metric after answer relevancy, and the
[sentinel-bundled compound reference issue](datasets.md#known-issue-sentinel-bundled-compound-references)
accounts for a measurable part of the remaining gap.

**Info filters pass rate** measures whether the information agent's parser extracts the
constraints the guest put on each topic (price, duration, notice, booking requirement),
which become that topic's retrieval filters. Labels list one constraint object per
topic, and the check compares the set of distinct constraint sets, so how the parser
words or splits a topic does not count. **Info reference subset pass rate** measures
whether the expected source documents appear in the set of documents retrieved for a
given query. A turn labeled `reference_in_reply` is checked against the reply alone,
which is how the catalog-overview cases verify that every category is named. Its misses
were `case_0009`'s misrouted turn in the first and third runs and `case_0180`'s room
service question in the second.

The filters pass rate missed the same two turns in every run. `case_0018`'s "I only have
30-minute" was read as an exact duration rather than a cap, and `case_0248` is the
misroute above, so the parser never ran. The previous runs' 99.4% came from a smaller
dataset scored on merged labels.

After these runs, `case_0018`'s turn and `case_0005`'s "I only have 20-minute" were
reworded to "30 minutes" and "20 minutes". "30-minute" is an adjective, so the parser
read it as the item's length, which its rules rightly treat as exact; no guest writes
"I have 30-minute", so the phrasing was an artifact of how the dataset was generated,
not a parser weakness worth testing. Reworded, the parser read each as a cap in 10 of
10 runs, and with `case_0248` reworded (see route accuracy above), the next runs should
miss none.

## Latency (end-to-end, ms)

Mean of the same three runs, at a `max_concurrency` of 10.

| Route | p50 | p95 | p99 |
|-------|-----|-----|-----|
| Refuse | 1,492 | 1,943 | 4,125 |
| Info | 5,480 | 11,194 | 17,027 |
| Booking | 5,776 | 8,296 | 10,653 |
| Booking + info | 5,912 | 8,814 | 9,176 |
| Info + booking | 5,635 | 6,132 | 6,177 |

Refuse requests resolve fastest, since they are the router only. Info requests go
through the full RAG pipeline: parse, parallel retrieval, merge, respond. Booking
requests run a room search plus, on a propose call, an in-process pricing pass
against `room_availability`. The write itself happens later, on confirm, and is not
included in this per-turn latency. A split turn runs both agents at once, so it takes
about as long as the slower of the two. Its rows rest on the few turns of twelve cases,
so their tails are the least reliable figures here.

Tail latency is the least stable figure here: info p99 ranged from 12,562 ms to
25,345 ms and booking p99 from 9,248 ms to 12,348 ms across the three runs, against p50s
that moved by under 400 ms. Info p95 rose from 8.3 s in the previous runs to 11.2 s while
its p50 barely moved; these runs are the first with the per-topic parser, whose output
is longer, but provider-side variance on individual calls has not been ruled out. Treat
p50 as the reliable number and p99 as indicative.

## Next

- [Harness](harness.md) - how the evaluation runs and what it captures
- [Datasets and Baselines](datasets.md) - dataset schema, evaluators, baseline files
- [Stress Test](stress-test.md) - concurrency and double-booking under load
