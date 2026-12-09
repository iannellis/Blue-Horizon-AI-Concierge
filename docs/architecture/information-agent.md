# Information agent

![Information agent diagram](../images/information_agent.png)

The information agent answers questions about hotel services, amenities, and policies
using RAG over one pgvector table, `info_docs`. It is a **fixed workflow, not a
tool-calling agent**: the graph below runs the same six nodes in the same order on every
info-routed turn, with no loop and no LLM decision about which retriever to call.

## Pipeline

```
START -> parse -> +-- query_faq -------+
                  |                    |
                  +-- query_amenities -+-> merge -> respond -> END
                  |                    |
                  +-- query_services --+
```

1. A **parse** node splits the user message into items, one per topic, each with a
   search string and the constraints the guest put on that item: price bounds,
   duration bounds, booking requirements, and notice time. The node embeds the
   searched items' strings in one request.
2. Three **retrieval** nodes run in parallel, one per source (FAQ, amenities,
   services), each a cosine search over the rows of `info_docs` with that `source`,
   using the vectors the parse node produced. Amenities and services search each
   item's vector with that item's own constraints.
3. A **merge** node merges and deduplicates the retrieved context.
4. A **respond** node generates the final answer from the merged context.

Embeddings are produced with OpenAI (`text-embedding-3-small`) and stored in the
`embedding` column of `info_docs`, a pgvector column in the same Neon database as the
bookings. The sub-queries are embedded once per turn, in the parse node, through
`langchain_openai`'s `OpenAIEmbeddings`, with newlines replaced by spaces to match how
the rows were embedded. If that request fails, every retriever returns nothing and the
reply is generated from an empty context. Retrieval is capped by
`[info.retrieval].top_k` per source and `max_context_items` overall, so a question that
parses into many sub-queries cannot grow the context without bound. At most `[info.retrieval].max_queries` sub-queries are
searched. Any past it are named on a `Not searched:` line at the end of the context, so
the reply tells the guest to ask about them separately instead of reading the missing
results as the hotel not offering them.

When a message asks for listings on several topics, the respond prompt gives each topic
with a relevant result one card before any topic gets a second, and names the topics
that did not fit in `top_k` cards.

Each search is one SQL statement of the form `WHERE source = ... AND <filters> ORDER BY
embedding <=> query LIMIT top_k`. The score is `1 - cosine distance`. The item's
constraints become the filter clause: `build_filters` turns price bounds, duration
bounds, the booking requirement, and the notice time into plain SQL over `STORED`
generated columns of `info_docs` (`price`, `duration`, `min_notice_hours`,
`booking_required`), so filtering happens in the database rather than on fetched
results. There is no approximate-nearest-neighbour index: the table holds about 80
rows, an exact scan is effectively instant, and an index would only add recall error.

An overview question such as "what services do you offer?" names no topic, so top-k
retrieval can only return a few arbitrary items. To answer it in full, `startup_check`
reads every amenity `category` and service `service_type` from `info_docs` (the two
`SELECT DISTINCT` lists, combined with `UNION`) and renders them into the respond prompt
as `$catalog_categories`. For an overview question the prompt lists those names instead
of cards. When the guest stated a feeling ("I'm bored") instead of asking, the list is
preceded by one sentence that answers it and names the few entries that suit it best.
The category names are read once per process, so a catalog reload takes effect on the next
restart. The prompt also names the on-site facilities from the FAQ (fitness center,
pools, restaurants), which are not catalog items. That line is fixed text, so it must be
edited by hand if those FAQ answers change.

## Database access

Retrieval connects through `PGSQL_RO_DB_URL` as `bh_agent_ro`, the same read-only role
the booking agent's `search_rooms` uses. That role holds `SELECT` on `rooms`,
`room_availability`, and `info_docs` and nothing else, and `info_docs` carries no guest
data. The agent has no pool of its own: it borrows the booking agent's read-only
`psycopg` `AsyncConnectionPool` (sized by `[booking.db.pool]`, with `check_connection`
and `max_idle_s` so a connection Neon has suspended is not handed out), and each search
runs under `SET TRANSACTION READ ONLY`.
Transient connection errors are retried with `tenacity` per `[info.db.retry]`. Eval
overrides of the read-only URL apply to retrieval as well. See
[Configuration](../guides/configuration.md).

At startup, after the booking agent has checked the read-only credentials, opened the
pool, and proven it read-only, the information agent receives that pool and validates that `info_docs` exists, that its `embedding` column has `[info.retrieval]
vector_dims` dimensions, and that every source has rows. It refuses to become ready
otherwise.

Loading is separate: `python -m blue_horizon.load_data.information_pgsql` builds and
embeds the rows, and it runs on the Parent branch after the booking loader, so a Neon
branch reset restores the information data together with the bookings. The loader's
schemas allow no missing values: a gap in a source dataset fails the load rather than
being defaulted, since a price defaulted to 0 would pass every `max_price` filter.

## Why a workflow instead of an agent

The information agent was originally built with LangChain's `create_agent`, giving the
LLM a set of retrieval tools and letting it decide which to call.

That failed in a specific and instructive way. The retrieval tools apply the parsed
constraints as **filters** on the vector search: a query for a spa treatment under $150
with at most four hours' notice filters the services index down accordingly. When
nothing matches those filters, the tool correctly returns an empty result. But an empty
tool result reads to the LLM as a *failure*, not as an answer. The model would retry the
same tool, loosen the filters on its own initiative, apologise for a technical problem,
or fabricate a plausible-sounding service to fill the gap. The correct response - "we
have no spa treatment matching those constraints" - was the one outcome it would not
reliably produce.

The fix was to notice that the process is the same every time. There is no genuine
decision for the model to make about which indices to search, because the answer is
always "all three, in parallel, with the parsed filters applied." Once that is a fixed
graph rather than a tool-calling loop, an empty retrieval is just an empty slice of the
merged context. The respond node sees the context it sees and answers from it. Nothing
in the control flow interprets emptiness as an error, because nothing in the control
flow is deciding anything.

This also removed a class of latency variance. A tool-calling agent takes an
unpredictable number of LLM round trips; this graph takes exactly two (parse and
respond) plus three parallel vector searches.

!!! note "The general lesson"
    Reach for an agent when the model genuinely needs to choose. When the sequence of
    steps is knowable in advance, a workflow is cheaper, faster, and - because it
    removes the model's opportunity to misread a correct-but-empty result as a
    malfunction - more reliable. See
    [Design Decisions](../design-decisions.md#the-information-agent-is-a-workflow-not-an-agent).

## Filters and the no-match path

Constraint extraction is driven by
[`system_prompts/information_parser.txt`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/blue_horizon/system_prompts/information_parser.txt).
Getting the parser to leave filters unset when the user did not actually constrain
anything took several rounds of prompt work: an over-eager parser that invents a
`max_price` from a passing mention of budget filters out valid results. The eval
suite's `info_expected_filters_pass_rate` metric exists to hold that line, comparing the
parser's extracted filters against hand-labelled expectations per turn.

The parser does not combine constraints across topics. It reports each item's
constraints separately, and each item is searched with its own, so a "$20 snack and a
spa treatment" request caps the snack's price without filtering the spa. The filter
metric's labels are per topic too, and it compares them with the parser's items.

The no-match response was separately softened. An early version replied with a blunt
"I could not find exactly what you requested", which is accurate but unhelpful; the
current prompt asks for a response that states what was not found and offers what is
available nearby.

## Merge, formerly rerank

The merge node was originally named `rerank`, which overstated what it does. It merges
the three sources' results, deduplicates them, and applies the context ceiling. It does
not run a cross-encoder or any second-stage relevance model. The rename was cosmetic but
worth doing: a node named `rerank` invites a reader to assume a reranking model is in
the retrieval path when none is.
