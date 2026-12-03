# Architecture overview

The system is composed of an **orchestration layer** that routes between two agents:

- **[Information agent](information-agent.md)** answers questions about hotel services,
  amenities, and policies using RAG over a pgvector table in PostgreSQL.
- **[Booking agent](booking-agent.md)** searches availability with a typed, read-only
  search that runs fixed parameterized queries against a PostgreSQL database (the model
  supplies filter values, never SQL), and proposes bookings, cancellations,
  and modifications for the guest to confirm. It never writes to the database itself.

Both sit behind the [orchestration graph](orchestration.md), which classifies each
incoming message, dispatches it, and maintains conversation history.

Separately, an **[MCP server](booking-agent.md#mcp-server)** exposes the booking agent's
room search, and nothing else, to any MCP client. It reuses the same search code over the
same read-only role, without the router, the information agent, or any write path.

## Runtime topology

| Component | Technology | Role |
|---|---|---|
| Agent backend | LangGraph + FastAPI | Routing, RAG, typed room search, proposal lifecycle |
| Chat UI | Streamlit | Guest session, stage indicator, confirmation dialog |
| MCP server | FastMCP on Prefect Horizon | Read-only `search_rooms` for MCP clients |
| Vector store | pgvector (`info_docs` table in the same Neon database) | FAQ, amenities, and services rows |
| Relational store | PostgreSQL on [Neon](https://neon.tech) | Rooms, availability, customers, bookings |
| Embeddings and chat | OpenAI | `text-embedding-3-small`, `gpt-5.6-luna` |
| Judge and RAG scoring | Google Gemini | Evaluation only, never in the serving path |

The backend and the UI run in a single container under `supervisord` in the deployed
configuration. The MCP server is deployed on its own, on Prefect Horizon. See
[Deployment and CI](../guides/deployment.md).

## Repository structure

```
blue_horizon/          # Main application package
  agents/
    information/       # RAG-based information agent
    booking/           # Read-only typed room search + server-owned booking writes
      factory.py         # Agent/tool construction: search_rooms (read-only) + propose_* tools
      proposal_pricing.py # Prices propose_* proposals for the dialog; no locks, no writes
      search.py          # search_rooms argument model and its two fixed, parameterized queries
      search_runner.py   # Runs a search with retry; shared with the MCP server
      write_ops.py       # commit_booking / cancel_booking / modify_booking -- the only writers
      queries.py         # Read-only list_bookings / list_customers / find_booking_for_rooms
      serialization.py   # JSON-safe display serializers and fmt_money; no write_ops import
      proposals.py       # In-process ProposalStore: propose -> confirm/dismiss lifecycle
      receipts.py        # App-authored confirmation/cancellation/modification receipt text
    orchestration/     # LangGraph router and manager
  api/
    app.py             # FastAPI application
  load_data/
    information_pgsql.py  # Builds the shared info records and loads them, embedded,
                          # into the pgvector info_docs table
    booking_pgsql.py      # Loads room/availability/customer/booking data and rebuilds
                          # booking tables in PostgreSQL
    booking_prepare.py    # Pure DataFrame preparation the loader runs; no database
    common.py             # Infrastructure both loaders share: repo root, connection
                          # string, role regrant, pickle reader
  system_prompts/      # System prompt templates (.txt)
  config.py            # Pydantic configuration models

ui/
  app.py               # Streamlit chat UI: guest session, proposal dialog, reservations panel

mcp_server/
  mcp_booking.py       # FastMCP server exposing only search_rooms, read-only
  requirements.txt     # The mcp dependency group, for Prefect Horizon's build

deploy/                # Docker/deployment configuration
  supervisord.conf     # Runs FastAPI + Streamlit under supervisord
  generate_secrets.py  # Writes Streamlit secrets from HF Space env vars
  requirements.txt     # Pinned production dependencies, generated from uv.lock

eval/                  # Evaluation framework

notebooks/             # Development and exploration notebooks
  eda.ipynb            # Exploratory data analysis
  information_agent.ipynb
  booking_agent.ipynb
  full_agent.ipynb     # End-to-end agent walkthrough
  orchestration.ipynb
  neonsql.ipynb        # Basic setup of SQL database and natural language querying

tests/                 # Pytest test suite
data/                  # Source data (CSV and pickled DataFrames)
docs/                  # This documentation site
```

## Request lifecycle

1. The UI posts to `POST /v1/chat` with a `thread_id`, a `customer_id`, and the message
   text, requesting SSE via `Accept: text/event-stream`.
2. The orchestration graph loads the thread's history from the `MemorySaver`
   checkpointer and runs the router LLM.
3. The router emits `info`, `booking`, or `refuse`. Refusals short-circuit with a
   configured message; the other two dispatch to the matching sub-agent.
4. Stage events stream to the UI as the sub-agent works.
5. If the booking agent calls a `propose_*` tool, a `proposal` event carries the stored
   proposal fields to the UI, which renders a confirmation dialog from those fields
   alone, never from the assistant's text.
6. A guest clicking **Confirm** calls `POST /v1/booking/confirm`, the only path that
   ever writes a booking. The application, not the model, authors the receipt.

See the [API Reference](../api.md) for the wire-level detail.

## Usage limits

Three limits bound what one visitor can spend on the model provider. Each is
enforced by the component that has the information to enforce it.

| Limit | Default | Enforced by |
|---|---|---|
| Message length (`[chat].max_message_chars`) | 1000 characters | The UI's input box, and `/v1/chat` with a `422` |
| Messages per visitor per rolling hour (`[chat].max_turns_per_hour`) | 25 | The UI |
| Turns of history the model sees (`[orchestration.orchestration].max_history_turns`) | 25 | `finalize`; see [Orchestration](orchestration.md#history-length) |

The hourly limit lives in the UI because the API sees only a `thread_id` and a
`customer_id`, and neither names the visitor: a **New Conversation** click makes a
new thread, and a guest goes back to the pool for the next visitor. The UI counts a
signed-in visitor by Google account, so a second tab does not grant a second
allowance. Without auth it counts by session, whose id survives a hard refresh
through the `sid` URL parameter. Like the guest claim registry, the count is held in
the Streamlit process and resets when it restarts. Every message sent counts, a resend
included, whether or not the turn then completes. A visitor at the limit sees how
many minutes remain, and the input re-enables on its own once a message ages out of
the hour.

These bound one visitor's spend, not the total. The hard ceiling on total spend is
the monthly budget on the deployment's OpenAI project, set outside this codebase.

A fourth limit protects the hotel's inventory rather than spend. One guest may hold at
most 60 room-nights (`[booking.limits].max_room_nights_per_guest`) across bookings made
in the last 24 hours, enforced inside the booking writes, so one visitor cannot sell the
hotel out for everyone else until the nightly reset. See
[Booking agent](booking-agent.md#room-night-limit).

## Logging

Both processes log to stderr, which `supervisord` forwards to the container log. The
API's logging is set up in its `lifespan` by `blue_horizon/logging_setup.py`, at the
level in `[logging]` (see [Configuration](../guides/configuration.md)). Every line
carries a timestamp, level, logger name, and the conversation's `thread_id` and
`customer_id`. The API binds those two values when a chat turn starts, and every task
LangGraph runs for the turn inherits them, so a line logged inside a node or tool names
its guest and conversation. The confirm, dismiss, and bookings endpoints run outside any
turn, so each binds the requesting `customer_id` itself; they show `-` for `thread_id`,
and the proposal lines they log name the thread in their text. A line logged outside
any request, such as one at startup, shows `-` for both.

When LangSmith tracing is on, each turn's run carries `thread_id` and `customer_id` in
its metadata, inherited by every child run, so traces can be filtered by guest.
LangGraph copies `thread_id` there from `configurable` on its own; the manager adds
`customer_id`, overriding any value a caller passed. Metadata goes to tracers only and
never to the model.

The container log is lost whenever the Space restarts, so when `AXIOM_API_KEY` and
`AXIOM_DATASET` are set, the API also ships every record to that Axiom dataset over
OTLP, using the OpenTelemetry SDK. Each record carries its message as the body, its
level as the severity, `thread_id` and `customer_id` as attributes when they are bound,
the source file, function, and line, any traceback, and `service.name` set to
`blue-horizon-api` (the MCP server, which shares this setup, passes `blue-horizon-mcp`).
The handler on the root logger only converts the record and queues
it; the SDK's batch processor sends from its own thread, so logging never waits on the
network. A batch that still fails after the exporter's retries is dropped and reported
on stderr, and the exporter's own log lines are never shipped. Shutdown sends what is
still queued. Closing the handler leaves shipping alone. uvicorn's startup closes every
handler already installed, while holding `logging`'s lock, but leaves them on the root
logger, and the MCP server installs its handlers before uvicorn starts. A close that
stopped shipping dropped every record after startup, and one that sent the queue
deadlocked, since the export thread logs too and waits on that lock. Shipping stops in
`stop_log_shipping`, or at exit.

The log is written so that a turn can be audited without a LangSmith trace. At `INFO`
it records:

| Event | Logged by |
|---|---|
| Router decision and dispatch | `orchestration/factory.py` |
| The turn's route, outcome, duration, LLM semaphore wait, and token counts | `orchestration/manager.py` |
| Retrieval counts per source | `information/factory.py` |
| Every `search_rooms` call, with its arguments, match count or error, and duration | `booking/search_runner.py` |
| A `propose_*` tool's refusal, with the `booking_id` the model named, and rejected `search_rooms` arguments | `booking/factory.py` |
| Every proposal created, confirmed, dismissed, refused, or not found | `booking/proposals.py` |

Each proposal line names the proposal, action, thread, guest, and dialog total, plus the
`booking_id` and confirmation number once written, so it stands on its own. At
`WARNING` it records a guest refused another guest's proposal or thread, a search or
commit that could not reach the database, and a search that failed unexpectedly.

Lines that measure something also carry the numbers as record attributes, so Axiom can
chart and aggregate them without parsing text. The turn line carries `route`, `outcome`,
`duration_ms`, `semaphore_wait_ms`, `input_tokens`, and `output_tokens`. The manager
logs it rather than the graph, since only the manager sees how long the turn waited
for one of the `llm_concurrency` slots before its first node ran. A wait that grows
while model time does not means turns are queueing. Tokens are counted by a
`UsageMetadataCallbackHandler` on the turn's config, which reaches every chat model
call in the turn; embedding calls are not counted. Every `search_rooms` line that
reached the database carries `duration_ms`, spanning its retries, so a cold database
start shows there. A confirm that attempted a write carries `action` and
`duration_ms`; a replayed confirm writes nothing and carries neither.

Guest messages, model replies, and `search_rooms` result rooms are never logged. An
error's traceback can still carry model output: a structured-output validation failure,
or LangChain failing to parse tool arguments, puts the values the model produced in the
exception text, and for the information agent those are search queries reworded from
the guest's message.

The UI logs at `INFO` under the `ui.app` logger: failed or timed-out chat requests,
failures to reach the API, and unexpected confirm statuses. Each line names the
`thread_id` and `customer_id` it concerns, where it has them. It holds the API's
`quiet_loggers` at `WARNING`, so its own requests to the API, including the health
poll, are not logged one line each.

Given the same two variables, the UI ships its records to the same dataset in the same
way, with `service.name` set to `blue-horizon-ui`, so a query can filter by process.
Because the UI imports no `blue_horizon` code, it does not use `logging_setup.py`: it
builds its own handler and reads the endpoint and batching settings from
`app_config.toml`'s `[logging.axiom]` section as data. A UI record carries `thread_id`
and `customer_id` as attributes under the same names as the API's, passed explicitly on
the logging call rather than bound per turn, so one query on either finds both
processes' lines. The provider's exit hook sends what is still queued when Streamlit exits.
