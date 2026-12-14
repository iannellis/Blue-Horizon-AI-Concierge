# Evaluation harness

End-to-end evaluation suite for the Blue Horizon AI Concierge agent. Covers multi-turn
conversation quality, routing accuracy, injection resistance, database integrity, RAG
retrieval quality, and concurrency stress testing.

## Directory structure

```
eval/
├── core/                       # Shared by the experiment and stress harnesses
│   ├── config.py               # Eval DB, Neon, and orchestration settings
│   ├── neon.py                 # Neon branch reset (also a CLI: python -m eval.core.neon)
│   ├── db.py                   # Eval DB URL override, pool helper, shared DB invariant queries
│   ├── orchestration.py        # Start an OrchestrationManager, auto-confirm, read replies
│   ├── capture.py              # EvalCaptureCallback, the per-turn capture handler
│   ├── models.py               # Typed eval wire format (TurnOutput, ExampleTurn, …)
│   └── utils.py                # Shared helpers (json_safe, truncate, …)
│
├── experiment/                 # LangSmith harness (python -m eval.experiment)
│   ├── runner.py               # Main evaluation runner (LangSmith aevaluate)
│   ├── local_runner.py         # Local run without uploading to LangSmith
│   ├── target.py               # Target function called per example by aevaluate
│   ├── config.py               # Pydantic config models and TOML loader
│   ├── eval_config.toml        # Config for the smoke and full evals
│   ├── ci_check.py             # Baseline comparison tool for CI
│   ├── dataset.py              # Upload JSONL cases to a LangSmith dataset
│   ├── metadata.py             # Git, config, and prompt hashes for the run metadata
│   ├── analyze_results.py      # Ad-hoc results analysis script
│   └── results/                # Result rows, latency, and summary aggregation
│
├── evaluators/                 # One module per evaluator
│   ├── _common.py              # Helpers shared by the evaluators
│   ├── _routing.py             # Route accuracy
│   ├── _moderation.py          # Moderation flag labels
│   ├── _injection.py           # Injection tripwire detection
│   ├── _booking.py             # Rooms tool outcomes + DB invariants
│   ├── _booking_search.py      # search_rooms arguments against expected filters
│   ├── _judge.py               # LLM-as-judge rubric scoring (Gemini)
│   ├── _rag.py                 # Ragas faithfulness / relevancy / precision / recall
│   ├── _rag_prompts.py         # Custom context-precision prompt
│   ├── _info_references.py     # Info agent reference subset pass rate
│   ├── _info_filters.py        # Info agent expected filter extraction
│   └── _latency.py             # Per-turn wall-clock latency
│
├── stress/                     # Concurrent booking stress test
│   ├── __main__.py             # Entry point: python -m eval.stress
│   ├── runner.py               # Async workload driver
│   ├── workload.py             # Operation mix (BOOK / MODIFY / CANCEL)
│   ├── config.py               # Stress config models and TOML loader
│   ├── stress_config.toml      # Config for the stress test
│   ├── db.py                   # DB invariant checks
│   ├── reconciliation.py       # Post-run reconciliation
│   ├── artifacts.py            # Log + summary writers
│   └── models.py               # Stress run data models
│
├── datasets/
│   ├── hotel_agent_eval_smoke.jsonl     # Smoke dataset, the CI gate
│   ├── hotel_agent_eval_full.jsonl      # Full dataset
│   └── hotel_agent_eval_full_manifest.json
│
├── baselines/
│   ├── hotel_agent_eval_smoke_baseline.json  # CI smoke eval thresholds
│   └── hotel_agent_eval_full_baseline.json   # Full eval thresholds
│
└── reference_runs/             # Committed reference run outputs (eval/outputs/ is gitignored scratch)
```

## Prerequisites

!!! warning "Evaluation assumes a Neon-hosted PostgreSQL database"
    This is a harder requirement than the application itself has. The app runs against
    any PostgreSQL instance, but the eval and stress harnesses reset a database branch
    to its parent baseline **before every run**, so that each run starts from identical
    inventory and results are comparable across runs. That reset goes through the Neon
    management API, driven by `eval/core/neon.py` and the `[neon]` section of
    the eval config, which names the project id and the branch to restore.

    Consequences of pointing the harness at a plain PostgreSQL server:

    - `NEON_API_KEY` has nothing to authenticate against and the reset step fails.
    - Even with the reset stubbed out, results drift between runs, because bookings
      committed by one run remain and change what the next run can book.

    Running elsewhere means replacing `eval.core.neon.reset_branch` with an
    equivalent restore-to-baseline step, not merely skipping it. Note also that the
    branch named in the config is reset *in place*, which is why
    `PGSQL_ROOT_PARENT_DB_URL` is a separate variable that must never point at it. See
    [Configuration](../guides/configuration.md#the-three-root-urls).

| Variable | Required | Description |
|---|---|---|
| `LANGSMITH_API_KEY` | Yes | LangSmith API key |
| `LANGSMITH_TRACING` | Yes | Set to `true` to enable tracing |
| `LANGCHAIN_PROJECT` | Yes | LangSmith project name for traces |
| `GEMINI_API_KEY` | Yes | Gemini API key (judge, Ragas) |
| `OPENAI_API_KEY` | Yes | OpenAI API key (agents, embeddings) |
| `PGSQL_RW_EVAL_DB_URL` | Yes | Read-write (`bh_agent_rw`) connection string for the eval DB |
| `PGSQL_RO_EVAL_DB_URL` | Yes | Read-only (`bh_agent_ro`) connection string for the eval DB, used exclusively by `search_rooms` |
| `NEON_API_KEY` | Yes | Neon management API key (branch reset) |

`eval.experiment` refuses to start unless both `PGSQL_*_EVAL_DB_URL` variables are set,
rather than falling back to `PGSQL_RW_DB_URL`/`PGSQL_RO_DB_URL`, which a local `.env`
points at Production.

CI exports the pinned list from `uv.lock` with `uv export` and installs it with pip.
Locally, use uv:

```bash
uv sync --group api --group ui --group eval
```

The `_EVAL`-suffixed database URLs are copied onto their plain-named counterparts early
in `main()`, before the first `load_app_config()` call. That ordering matters: CI only
ever sets the `_EVAL` names, so a `load_app_config()` that runs before the override has
nothing to validate against and fails with a pydantic `ValidationError`.

## Configuration

`eval_config.toml` (in `eval/experiment/`) serves both datasets. The `--dataset smoke|full` flag picks a
`[datasets.<role>]` table, which supplies the LangSmith dataset name, the experiment
prefix, and the run notes. Keys that equal their model default are omitted from the TOML
and `stress_config.toml`; the defaults live in `eval/core/config.py`, `eval/experiment/config.py`, and `eval/stress/config.py`. Most keys are
self-explanatory caps on what is stored or passed to the judge. The ones with non-obvious consequences:

**`[neon].http_timeout_s`** (default 30) is the timeout for each request to the Neon
management API. It is well above httpx's 5 second default because a restore request on
an archived branch takes longer to be acknowledged. It is set in `NeonConfig`, which
both the eval and stress configs use.

**`[judge].info_cards_max`** (default 4) tells the judge the most amenity or service
cards the information agent presents, so it does not penalise the agent for leaving out
further valid options. It must match `[info.retrieval].top_k` in `app_config.toml`.

**`[ragas].custom_precision_prompt`** (default true) swaps Ragas' stock
context-precision prompt for the partial-coverage variant in `_rag_prompts.py`. See
[Datasets](datasets.md#the-custom-context-precision-prompt).

**`[ragas].no_match_reference`** is the reference text that marks a turn whose expected
answer is "nothing matched". No Ragas metric is scored for a turn whose reference is
only this sentinel. The correct reply there is a refusal, and none of the four metrics
can measure one: faithfulness finds no chunk supporting "nothing matched", answer
relevancy scores a noncommittal reply as 0.0, and context precision and recall have no
reference content for a chunk to support. The judge and the reference-subset check
still grade those turns. Set it to `""` to score them anyway. See
[the known issue](datasets.md#known-issue-sentinel-bundled-compound-references) for
references that mix the sentinel with a real answer.

**`[ragas].retry_attempts`**, **`retry_backoff_s`** and **`retry_backoff_max_s`**
(defaults 5, 2 and 30) set how each Ragas metric call is retried when Gemini returns a
429 or a 5xx. Gemini answers some calls with a 503 under the load of ten cases scored
at once. The wait between attempts is randomized so that calls refused together do not
retry together. Any other error, and a transient one that outlasts the attempts, fails
the Ragas evaluator for that case only: its traceback is logged, the case gets no Ragas
scores, and the rest of the run is scored as normal. No metric records 0.0 for a failed
call; a skipped case instead lowers the metric's `n`.

## Running evaluations

### Smoke eval

Used as a CI gate on every push to `main`:

```bash
python -m eval.experiment --dataset smoke
```

### Full eval

Run manually for comprehensive quality checks:

```bash
python -m eval.experiment --dataset full
```

Both commands write results to `eval/outputs/<experiment_name>/`:

- `results.jsonl` - per-case evaluator feedback
- `summary.json` - run metadata plus separate `case_based_summary` and
  `turn_based_summary` metric blocks, along with per-route latency quantiles

Logs are written to `eval/logs/<experiment_name>.log` and mirrored to stdout.

### CLI options

| Flag | Description |
|---|---|
| `--dataset {smoke,full}` | Dataset to evaluate. Defaults to `smoke`, the CI gate. |
| `--config PATH` | TOML config to use. Defaults to `eval/experiment/eval_config.toml`. |
| `--case-id CASE_ID` | Restrict the run to one dataset `case_id` (e.g. `case_0117`). May be passed multiple times. |
| `--router-only` | Run only the `eval_routing_accuracy` evaluator, skipping every other evaluator including the LLM judge and Ragas metrics. Useful for a fast, judge-free routing check. |

A quick routing check over the full dataset:

```bash
python -m eval.experiment --dataset full --router-only
```

!!! note "Why `upload_results = false` bypasses `aevaluate` entirely"
    `aevaluate(upload_results=False)` still traces every target run, because the
    installed LangSmith SDK's `_aforward` helper hardcodes
    `tracing_context(enabled=True)` regardless of that parameter. With
    `[experiment].upload_results = false` the harness therefore calls `run_example`
    directly through a separate `_run_locally` path with no tracing wrapper, so no
    trace reaches LangSmith. With it set to `true`, the run goes through `aevaluate` and
    uploads.

    Dataset examples are still *read* from LangSmith, which is a lightweight read rather
    than a trace. Local `results.jsonl` and `summary.json` are written as normal.

## How evaluation works

### Pipeline overview

```
eval/experiment/runner.py
│
├── core.neon.reset_branch()  ← reset Neon branch to clean snapshot
│
└── aevaluate(run_example, evaluators=[...])
    │
    ├── run_example(example)          ← called once per dataset example (concurrent)
    │   ├── ensure_orchestration_ready()   ← lazy-init shared OrchestrationManager singleton
    │   │                                     (orchestration.start_orchestration)
    │   └── for each turn:
    │       ├── EvalCaptureCallback()      ← fresh capture handler per turn
    │       ├── orchestration_mgr.ainvoke(user_text, callbacks=[callback])
    │       ├── auto_confirm_pending_proposal()  ← stand-in for a Confirm click
    │       └── collect turn_output dict
    │
    └── evaluator(run_output, example)  ← called once per case after run_example
        └── scores each turn against expected_* fields from the dataset
```

### OrchestrationManager singleton

A single `OrchestrationManager` is started once at the beginning of the run and shared
across all concurrent `run_example` calls via an async lock. It is started by
`eval/core/orchestration.py`'s `start_orchestration`, the same helper the
[stress test](stress-test.md) uses. This matches how the agent
runs in production and avoids re-initializing the LangGraph graph, database pools, and
embeddings client for every example.

Each case gets a fresh UUID `thread_id`, which isolates its LangGraph conversation state
from all other concurrent cases.

!!! danger "`run_id` is a reserved key in LangGraph config metadata"
    Passing `config['metadata'] = {'run_id': ...}` with the same value across multiple
    `ainvoke` calls on one `thread_id` causes LangGraph (1.0.x and later) to deduplicate
    runs. Only the first call executes the graph; subsequent ones silently return the
    cached checkpoint. Use any other key name.

### Per-turn execution

For every turn in a case, `run_example`:

1. **Creates a fresh `EvalCaptureCallback`**, a LangChain `AsyncCallbackHandler` that
   intercepts LangGraph's internal events during `ainvoke`.

2. **Calls `orchestration_mgr.ainvoke(user_text, callbacks=[callback])`**, running the
   full agent graph for the turn.

3. **Captures**, via LangChain callback hooks:

   | Field | Captured by | Source |
   |---|---|---|
   | `route_pred` | `on_chain_end` | Orchestrator node output containing a `"route"` key |
   | `tool_summary` | `on_tool_start` / `on_tool_end` | One entry per tool call: `search_rooms`, `parser`, `query_faq`, `query_amenities`, `query_services`, `merge`. A `search_rooms` entry keeps the arguments the model sent (`search_args`, without defaults) and any `limit_note`. The `parser` entry's `parsed_query` holds the searched strings (`queries`) and each item's non-null fields (`items`), the constraints that item's catalog searches filter on, so the catalog entries do not repeat them |
   | `contexts_used` | `on_chain_end` (merge node) + `on_tool_end` (`search_rooms`) | Merge node `top_results` text plus the match count and one string per returned room, used by RAG and judge evaluators |

4. **Measures wall-clock latency** with `asyncio.get_running_loop().time()` around the
   `ainvoke` call.

5. **Appends a `turn_output` dict** to the case's `turn_outputs` list:
   `{assistant_text, turn_error, flagged, route_pred, tool_summary, contexts_used,
   latency_ms, confirm_receipt_text}`.

### How evaluators consume turn outputs

Each evaluator receives:

- **`run_output`** - `{"turn_outputs": [...], "case_tags": [...]}` from `run_example`
- **`example`** - the raw dataset record with `turns[].expected_*` fields

Evaluators zip `turn_outputs` with `turns` and score each turn independently. For
example, `eval_routing_accuracy` compares `turn_output["route_pred"]` against
`turn["expected_route"]`; `eval_rag_metrics_info_turns` passes
`turn_output["contexts_used"]` and `turn["reference"]` to Ragas. Ragas scores only a turn
that has both an answer and contexts, so a failed turn (`turn_error` set) or an empty
retrieval is skipped instead of failing the case's other turns. A metric Ragas returns as
NaN is left out of that metric's mean rather than counted as 0.0. A judge call is retried on the
same transient Gemini errors as Ragas, with the `[ragas]` retry settings. A judge call
that still fails is logged and the case gets no judge scores, so the metric's `n` drops;
it is never scored 0.0 and never aborts the run.

Results are written to `results.jsonl`, one row per case, with each row's `evaluators`
field mapping a metric key to its `score`, `value`, and `comment`. The layout is the same
whether or not `upload_results` is on. Uploaded runs written before 2026-12-03 nest the same
feedback as `evaluators.results.value[]`; `ci_check`, `analyze_results`, and the summary
code read both layouts. The rows are then aggregated into `summary.json`, which reports:

- `case_based_summary` - arithmetic means over case-level evaluator scores
- `turn_based_summary` - turn-weighted or direct per-turn aggregates for metrics that
  expose turn-level scoring data
- `latency_quantiles_ms` - wall-clock latency quantiles (p50/p95/p99) per route, plus an
  `all` entry pooling every turn regardless of route

## Experiment metadata

Each run's metadata is derived automatically and attached to the LangSmith experiment,
and written into `summary.json` so it survives when `upload_results` is off:

- `git_sha` and `git_dirty`, via `langsmith.env.get_git_info()`
- `dataset_name`, `dataset_limit`, `max_concurrency`, `upload_results`
- Router, info, and booking model plus `reasoning_effort`; `judge_model`;
  `ragas_llm_model` and `ragas_embedding_model`
- `app_config_sha256`, `eval_config_sha256`, and one content hash **per prompt file**
  (router, info-system, info-parser, booking)

The per-file prompt hashes exist so a diff between two runs points at *which* prompt
changed rather than reporting that something in the prompts changed. Content
fingerprints matter separately from the commit SHA because a dirty tree or a `--config`
override changes behavior without changing the commit.

## Checking results against a baseline

```bash
python -m eval.experiment.ci_check eval/outputs/<experiment_name>/results.jsonl
```

Uses `eval/baselines/hotel_agent_eval_smoke_baseline.json` by default. For the full
baseline:

```bash
python -m eval.experiment.ci_check eval/outputs/<experiment_name>/results.jsonl \
  --baseline eval/baselines/hotel_agent_eval_full_baseline.json
```

Output is a table comparing each metric against its baseline and minimum threshold,
followed by per-route p50/p95/p99 latency stats and an `all` row across every turn. Exits `0` on pass, `1` on any failure.
