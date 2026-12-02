# Configuration

All tunable parameters live in
[`blue_horizon/app_config.toml`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/blue_horizon/app_config.toml).
The file is structured into sections that map to the Pydantic models in
[`blue_horizon/config.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/blue_horizon/config.py).
The models carry no defaults for TOML values, so the TOML is the single source of each
value and a missing key fails at startup. Every LLM section (`[orchestration.llm]`,
`[orchestration.injection_check_llm]`, `[info.llm]`, `[booking.llm]`) has the same five
fields and is typed by the one `LlmConfig` model.

| Section | Controls |
|---------|----------|
| `[orchestration]` | Router and injection check LLMs, moderation model, timeouts, retry backoff, concurrency limit, history length |
| `[chat]` | The longest message a guest may send, and how many messages one visitor may send per hour |
| `[info]` | Information agent LLM, embeddings model, database pool and retry, retrieval `top_k` |
| `[booking]` | Booking agent LLM, search bounds, DB pool settings |
| `[booking.proposals]` | `ttl_s`, how long an unconfirmed proposal stays in the in-process store before it is purged |
| `[booking.limits]` | How many room-nights one guest may book in a rolling window |
| `[load_data]` | Paths to the source data pickles, and `seeded_customer_count` |
| `[logging]` | The API's root log level, the third-party loggers kept quiet, and the endpoint and batching for log shipping to Axiom |
| `[mcp_server.rate_limit]` | The MCP server's request rate, shared by all callers |

Neon branch management (project ID, branch name, reset tuning) lives entirely in
`eval/`, not here - the serving app has no Neon management awareness. See
[Evaluation](../evaluation/harness.md#prerequisites).

## Notable settings

**`[orchestration.orchestration].llm_concurrency`** (default 25) caps concurrent LLM
pipeline executions. It prevents tokens-per-minute exhaustion under high concurrency,
which otherwise fails every in-flight request at once rather than making a few wait.
The value is sized against the OpenAI project's rate limits of 10M tokens and 10,000
requests per minute. A turn makes four or five model calls of roughly 20k input tokens
in total and takes about 5 seconds, so 25 concurrent turns come to about 6M tokens per
minute, leaving room for longer turns and for the embedding calls that share the quota.
The eval judge runs on Gemini outside this semaphore, so its rate limits do not bear on
this value.

**`max_output_tokens`** in `[orchestration.llm]` (default 1000), `[info.llm]`, and
`[booking.llm]` (default 8000 each) caps the tokens one model response may generate,
reasoning tokens included. It is sent as the Responses API's `max_output_tokens`. The
`timeout_s` beside it does not bound cost: it stops the client waiting, not the provider
generating, and each of the `max_retries` asks for another full response. The router
gets less because it runs with no reasoning and returns one route. A response that
reaches the cap comes back cut short, so keep the info and booking values well above
what a medium-effort answer needs.

**`[orchestration.injection_check_llm]`** configures the injection check that runs
beside the router on every guest message that passes moderation, with the same five
fields as `[orchestration.llm]`. It defaults to the router's model with reasoning effort
`none`, the setting it was measured at, and `max_output_tokens` 100, since it returns a
single boolean. Its prompt is
`[orchestration.prompts].injection_check_prompt_filename` (default
`injection_check.txt`), and `[orchestration.orchestration].injection_check_timeout_s`
(default 30) caps the node's wall-clock time. A check that fails after its retries
fails the turn. See [Orchestration](../architecture/orchestration.md#injection-check).

**`[orchestration.moderation]`** sets the OpenAI moderation model (default
`omni-moderation-latest`) that checks every guest message before the router and every
reply before the guest sees it, with its own `timeout_s` (default 10) and `max_retries`
(default 2). The endpoint is free, but each check adds a request to the turn, two per
answered turn. A check that fails after its retries fails the turn rather than skipping
moderation. See [Orchestration](../architecture/orchestration.md#moderation).

**`[orchestration.orchestration].max_history_turns`** (default 25) is how many completed
guest turns a thread's history keeps. The router and the chosen sub-agent are sent the
whole history on every turn, so without a cap each message in a long conversation costs
more than the one before it. Older turns are dropped when each turn finalizes, which
means a guest who refers back further than this is asking about something the
concierge no longer sees. See
[Orchestration](../architecture/orchestration.md#history-length).

**`[chat]`** bounds what one visitor can spend on the model provider. Both the API and
the UI use it. Like `[logging.axiom]`, the UI reads it straight from the TOML file, so
renaming a key breaks the UI even though the API's typed config would still load.

- `max_message_chars` (default 1000) is the longest message `/v1/chat` accepts. A longer
  one gets a `422` before any model call. The UI's input box stops at the same length,
  so a guest never sees that rejection.
- `max_turns_per_hour` (default 25) is how many messages one visitor may send in any
  rolling hour, a resend included. Only the UI enforces it, since only the UI knows who
  the visitor is: a signed-in visitor is counted by account id, and without auth,
  by session. The API never reads this key. See
  [Architecture](../architecture/index.md#usage-limits).

**`[mcp_server.rate_limit]`** is read only by the MCP server. `max_requests_per_second`
(default 2.0) is the sustained rate, and `burst_capacity` (default 20) is how many
requests it admits at once after an idle spell. Every MCP request counts, not just
`search_rooms` calls, so a client's connection handshake and tool listing use up some
of the burst. The bucket is shared by all callers; see
[Booking agent](../architecture/booking-agent.md#mcp-server).

**`[booking.agent].default_search_results`** (default 4) is how many rooms one
`search_rooms` call returns when the model does not set `limit`. The result also carries
`matching_count`, the number of rooms that matched, so a small default does not stop the
agent answering "how many" questions.

**`[booking.agent].max_search_results`** (default 15) is the most rooms one search
returns, whatever `limit` the model asks for. A larger `limit` is clamped to it, and the
result gets a `limit_note` saying the list was cut, so a guest who asks for every room
is told they are seeing part of the list. It bounds the tokens a search adds to the
turn, which matters more than a row count: the rooms come back with their full amenity
lists. `default_search_results` may not exceed it.

**`[booking.agent].max_search_calls_per_turn`** (default 4) caps `search_rooms` calls in
one guest turn, enforced by LangChain's `ToolCallLimitMiddleware` rather than by the
prompt. A call past the limit gets an error result and the model has to answer with what
it already found. Together with `max_search_results`, it bounds what one guest message can cost.

**`[booking.agent].max_model_calls_per_turn`** (default 8) caps the booking agent's
model calls in one guest turn, counting every tool round and the final reply. It is
enforced by LangChain's `ModelCallLimitMiddleware`, and a turn that reaches it fails
with the `internal` code rather than answering. The search cap does not bound the loop
on its own: a refused search, or a call to any other tool, still costs another model
call. It is set below what `booking_timeout_s` allows at medium reasoning effort, so a
looping model is reported as a defect rather than as a timeout. It must exceed
`max_search_calls_per_turn`, since each search takes one call and the reply another.

**`[booking.agent].max_search_room_numbers`** (default 10) caps how many room numbers
one search may name, so a search by room number stays within the same bound.

**`[booking.db.pool].max_size`** (default 10) is kept even though Neon's own pooler sits
in front of the database, because the app-side pool is what applies backpressure: a
request beyond the ceiling waits up to `timeout_s` for a connection instead of opening
another one.

**`[booking.db.pool].max_idle_s`** (default 240) closes idle connections before Neon's
serverless compute suspends at roughly 300 seconds, so the pool does not hand out
connections the server has already killed.

**`[orchestration.orchestration].init_retry_max_s`** (default 10) caps the wait between
startup attempts while a dependency such as Postgres is unreachable. A pending
wait is not cut short when the dependency returns, so this is also the worst-case delay
before the API becomes ready. An attempt is cheap, so a short cap costs little.

**`[booking.db.pool].reconnect_timeout_s`** (default 30) bounds how long a pool retries a
failed background connect before giving up. The retry delays double each time, and
while one is pending a new request does not start a fresh attempt; it just waits out
`timeout_s` and fails. With psycopg_pool's own default of 300 seconds, a pool could
still be sitting out a delay of a minute or more after the database became reachable
again. Once the pool gives up, the next request starts a fresh attempt immediately.
This does not change how long a single request waits for a connection; that is
`timeout_s`.

**`[booking.db.pool].min_size`** is 0, so no connections are held proactively. This
means the first query after an idle stretch pays a cold-start cost, which is why UI data
fetches use a 20-second timeout rather than the health check's 3 seconds.

**`[booking.db.retry].max_transient_retries`** (default 3) retries `search_rooms` after a
transient connection error such as a connection closed unexpectedly. Every retry is safe
because that pool connects as the read-only `bh_agent_ro` role, so there is no write on
it that a retry could duplicate.

**`[booking.proposals].ttl_s`** (default 1800) bounds the proposal store's size only. A
proposal reserves no inventory, so expiry costs a guest nothing beyond having to ask
again. Thirty minutes is long enough for a guest to step away before confirming.

**`[booking.limits].max_room_nights_per_guest`** (default 60) is the most room-nights
one guest may hold across bookings made in the last `room_night_window_hours`
(default 24). Sixty covers any stay a real guest would ask the demo for, such as three
rooms for a fortnight, and is about twice what the busiest guest books in a full eval
run, but stops one visitor from booking out a room type for weeks. The window matches
the nightly reset. Both the propose tools and the writes read these values; see
[Booking agent](../architecture/booking-agent.md#room-night-limit).

**`[info.retrieval].top_k`** (default 4) is both the number of candidates retrieved per
source and the most amenity or service cards the information agent presents. The eval
judge's `[judge].info_cards_max` must match it; see
[Evaluation](../evaluation/harness.md#configuration).

**`[info.retrieval].max_queries`** (default 4) is the most sub-queries the information
agent searches for one message. Each sub-query runs against all three sources, so this
bounds the retrieval fan-out. Sub-queries past it are not searched, and the reply names
them and asks the guest to ask about them separately. It matches `top_k`, since a message
with more listing topics than that cannot give each one a card anyway.

**`[info.retrieval].vector_dims`** (default 1536) must match the dimensionality of the
`info_docs.embedding` column, which is fixed by the embedding model. Startup reads the
column's type and refuses to become ready on a mismatch.

**`[info.embeddings].model`** embeds both the `info_docs` rows (at load time) and each
query (at serve time). Change it only together with a reload of `info_docs` and
`vector_dims`, since vectors from two models are not comparable.

**`[info.db.pool]`** and **`[info.db.retry]`** have the same shape and meaning as their
`[booking.db.*]` counterparts, with defaults of `max_size = 10`, `max_idle_s = 240`, and
`reconnect_timeout_s = 30`. The information agent's retrieval opens its own pool through
`PGSQL_RO_DB_URL`, as `bh_agent_ro`, so it shares the booking agent's database and
credentials but not its connections. `[info.db.retry]` bounds the retries of a search
that hit a transient connection error (`max_transient_retries`, default 3, with
`transient_retry_backoff_s` between them). Each search is an exact cosine scan of at
most 80 rows, so a connection is held for one short read-only transaction.

**Prompt filenames** under each `[*.prompts]` section are bare names, never paths. Every
prompt lives in the one folder named by that section's `folder`, relative to the
`blue_horizon` package root.

**`[load_data.*].data_path`** is relative to the repository root, the directory that
contains the `blue_horizon` package. The `[load_data.information]` section is read by
the pgvector information loader.

**`[load_data.booking_pgsql].seeded_customer_count`** (default 100) sets how many source
customers get the dense low `customer_id` block that the UI's guest assignment and the
eval and stress harnesses assume. It is the single source of truth that both
`booking_pgsql.py` and `write_ops.list_customers` read, so the two cannot drift apart.
It is also the most visitors the UI can serve at once, since each holds a guest until
ten minutes after they go idle. At 100, a burst of about 400 visitors an hour fits
before anyone sees the capacity message, which is more than `llm_concurrency` can serve
without queueing. Every one of the 100 is loaded with three or four pre-existing
bookings to demo against. Changing it takes a reload of the Parent branch, which
renumbers the seeded block, then a reset of every branch from Parent.

**`[orchestration.orchestration].unavailable_retry_after_s`** (default 5.0) is the
`Retry-After` seconds returned with a `/v1/chat` (and `/v1/customers`, `/v1/bookings`)
`503` while the orchestrator is not ready, in both the `STARTING` and `FAILED` readiness
states. Kept short by design: the init loop keeps retrying in both states, so a client
polling at this interval sees a transient outage recover on its own. See
[Orchestration](../architecture/orchestration.md#readiness).

**`[orchestration.messages].error`** is shown when a chat turn fails mid-flight: a
router or sub-agent timeout or exception, or a turn that produced nothing. It is
delivered as the message of an `error` event (or a 502 or 504 JSON body) and is never
written into conversation history, so the UI can offer its Send again button. A resend
is a genuinely safe next step here, so the string invites one, without claiming the
retry will succeed.

**`[orchestration.messages].database_unavailable`** replaces `.error` when a booking turn
fails because a booking tool could not reach the database. It is delivered the same way (a
JSON `503` body carries it too), names the cause, and invites a resend without asking
the guest to wait or retry on a schedule. See
[Orchestration](../architecture/orchestration.md#failed-turns).

**`[orchestration.messages].quota_exhausted`** replaces `.error` when OpenAI refuses a
turn because the project's budget or prepaid credit is spent. It is delivered the same
way (a JSON `503` body without `Retry-After` carries it too). Unlike `.error` and
`.database_unavailable`, it must not invite a resend: nothing the guest does helps until
an operator raises the limit, and the UI shows it without a Send again button. See
[Orchestration](../architecture/orchestration.md#failed-turns).

**`[orchestration.messages].failed`** is shown while readiness is `FAILED`: the last
startup attempt was classified permanent. Unlike `.unavailable` (shown for `STARTING`,
carrying no retry instruction because recovery is expected on its own), this string must
not offer a retry affordance the guest cannot act on - the process itself keeps
retrying regardless, but nothing the guest does changes that.

**`[logging].level`** (default `INFO`) sets the API's root log level. `INFO` is the level
the log is designed to be audited at; see
[Architecture](../architecture/index.md#logging) for what it records. `WARNING` keeps
only refusals and failures.

**`[logging].quiet_loggers`** (default `httpx`, `httpcore`, `httpx2`, `httpcore2`,
`openai`) are held at `WARNING` whatever `level` is. At `INFO` they log every request to
the model provider, which would outnumber the application's own lines several times
over. The `openai` SDK sends through `httpx2`, which logs under its own names rather
than `httpx`'s. The UI holds the same loggers at `WARNING`, since its `httpx2` calls to
the API, the health poll among them, would otherwise log one line each.

**`[logging.axiom]`** tunes log shipping, which is switched on by the `AXIOM_API_KEY` and
`AXIOM_DATASET` environment variables, not by this section. Both the API and the UI
use it. The UI reads it straight from the TOML file, since it imports no `blue_horizon`
code, so renaming a key breaks the UI's shipping even though the API's typed config
would still load. `[logging].level` applies to the API only; `quiet_loggers` applies to
both.

- `otlp_endpoint` is Axiom's OTLP logs URL for the organization's edge region,
  `us-east-1` here. An organization in another region needs that region's domain.
- `batch_size` (default 512) caps the records in one request and must not exceed
  `max_queue_size`, or startup fails.
- `max_queue_size` (default 2048) caps the records held while Axiom is slow or
  unreachable. Past it the oldest queued record is dropped, so an outage costs the
  earliest lines of the outage, never memory.
- `flush_interval_s` (default 2.0) is the time between scheduled sends. It is roughly
  how far Axiom lags the process, and roughly the most a hard crash can lose.
- `export_timeout_s` (default 10.0) bounds one send, retries included, before its batch
  is dropped. It also bounds how long a restart waits on each batch still queued.

**`statement_timeout` is not in this file.** It is set at the database role level, with
`ALTER ROLE`, so that it applies under PgBouncer transaction pooling, where a
per-connection `SET` would not reliably survive. It bounds every statement the booking
agent issues, including the room searches that `search_rooms` runs as `bh_agent_ro`. It is
applied by `blue_horizon/load_data/regrant_booking_agent_role.sql`, which the data loader
runs on Parent, and a branch reset carries it to every child branch along with the
grants. See [Running Locally](running-locally.md#1-create-the-database-roles).

**`search_path` is not set at the role level.** The agent roles use the PostgreSQL
default of `"$user", public`, which resolves to `public` because no schema is named after
either role. Code paths that depend on it, such as `db_utils` and the loader, issue
`SET search_path TO public` on their own connections.

## Environment variables

Runtime secrets are read from a `.env` file or from the environment. Both the API and
the UI call `load_dotenv()` at startup, so a single `.env` file in the project root
covers both processes when running locally.

### Required

| Variable | Description |
|----------|-------------|
| `OPENAI_API_KEY` | OpenAI API key |
| `PGSQL_RW_DB_URL` | PostgreSQL URL authenticated as the read-write `bh_agent_rw` role. Backs `write_ops` (booking commits), `/v1/customers`, and `/v1/bookings`. Never reachable from the model. |
| `PGSQL_RO_DB_URL` | PostgreSQL URL authenticated as the read-only `bh_agent_ro` role. The *only* database connection the model's `search_rooms` tool can use; Postgres itself refuses any write attempted through it. |

!!! warning "The roles are not created automatically"
    `bh_agent_rw` and `bh_agent_ro` must already exist in the database with passwords
    set before these URLs will work, and on Neon they must exist on **every branch**
    these URLs point at, since a role belongs to a branch rather than to the project.
    See [Running Locally](running-locally.md#1-create-the-database-roles) for the
    creation step and the per-branch trap.

    Pointing both URLs at the same role silently defeats the read-only guarantee, which
    is why `startup_check` refuses to start if a trial write through the read-only URL
    succeeds.

### Optional

| Variable | Description |
|----------|-------------|
| `PGSQL_ROOT_PARENT_DB_URL` | Schema-owner URL for the **Parent** branch specifically. Used only by the data-loading tooling; not read by the API or UI at runtime. Required to load data, not to start the app afterward. |
| `LANGSMITH_API_KEY` | LangSmith API key, enabling tracing |
| `LANGSMITH_TRACING` | Set to `true` to activate tracing (requires `LANGSMITH_API_KEY`) |
| `LANGCHAIN_PROJECT` | LangSmith project name to log traces under |
| `GOOGLE_CLIENT_ID` | Google OAuth client ID, enabling the login gate in the UI |
| `GOOGLE_CLIENT_SECRET` | Google OAuth client secret (required when `GOOGLE_CLIENT_ID` is set) |
| `OAUTH_CLIENT_ID`, `OAUTH_CLIENT_SECRET` | Hugging Face OAuth credentials, offering Hugging Face sign-in. Injected by the Space platform because of `hf_oauth: true`; set them by hand only to test locally |
| `COOKIE_SECRET` | Secret used to sign the Streamlit auth session cookie (required when OAuth is enabled) |
| `AXIOM_API_KEY` | Axiom API token with ingest permission. The API and the UI ship their logs to Axiom only when this and `AXIOM_DATASET` are both set. `tests/conftest.py` blanks it, so test runs never ship |
| `AXIOM_DATASET` | Axiom dataset the API and the UI ship their logs to |

### The three root URLs

Three separate schema-owner variables exist, and confusing them is destructive. They are
deliberately named so that they cannot be mistaken for one another:

| Variable | Branch | Read by |
|---|---|---|
| `PGSQL_ROOT_PARENT_DB_URL` | **Parent only** | `booking_pgsql.reload_sql_tables` and the regrant script |
| `PGSQL_ROOT_DB_URL` | Whatever branch a `db_integration` run targets | One test in `test_db_invariants.py`; skips gracefully if unset |
| `PGSQL_ROOT_EVAL_DB_URL` | Development | Copied onto `PGSQL_ROOT_DB_URL` by `tests/conftest.py` and by CI |

`reload_sql_tables` drops and recreates tables, so it must never run against a branch
that gets reset in place. That is the entire reason `PGSQL_ROOT_PARENT_DB_URL` has its
own name rather than sharing `PGSQL_ROOT_DB_URL`. See
[Design Decisions](../design-decisions.md#test-databases-are-separated-from-production-by-construction).

### Eval-only variables

The evaluation harness uses `_EVAL`-suffixed variants, documented in
[Evaluation](../evaluation/harness.md#prerequisites). `tests/conftest.py` copies them
over their plain-named counterparts so a local test run cannot touch Production.
