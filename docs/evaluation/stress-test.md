# Stress test

Simulates concurrent users performing BOOK, MODIFY, and CANCEL operations against the
booking agent, then checks database invariants and reconciles expected against actual
state.

```bash
python -m eval.stress
```

It reads `eval/stress/stress_config.toml` and takes no arguments. `PGSQL_RW_EVAL_DB_URL` and
`PGSQL_RO_EVAL_DB_URL` are required: the run refuses to start without them rather than
falling back to `PGSQL_RW_DB_URL` / `PGSQL_RO_DB_URL`, which a local `.env` points at
Production.

It drives the agent through the same `eval/core/orchestration.py` helpers as the LangSmith
harness: `start_orchestration` starts the `OrchestrationManager`, and
`auto_confirm_pending_proposal` confirms each proposal as a guest clicking Confirm would.

Artifacts are written to `eval/outputs/stress_<timestamp>/` and logs to `eval/logs/`.

## Configuration

| Setting | Default | Description |
|---|---|---|
| `stress.workload.users` | 50 | Concurrent simulated users |
| `stress.workload.ops_per_user` | 5 | Operations per user |
| `stress.targets.hot_target_count` | 10 | High-contention target rooms |
| `stress.targets.hot_target_probability` | 0.8 | Probability of picking a hot target |

## Results

50 simultaneous sessions with 5 booking operations each - 250 operations total, with
`book`/`modify`/`cancel` weighted 50/25/25 - biased 80% of the time toward a hot subset
of 10 room and date targets to force contention. Every operation went through the full
propose-then-auto-confirm path, the harness's stand-in for a human clicking Confirm, so
this exercises real commits under load rather than just proposals.

Run of 2026-12-14, in `eval/reference_runs/stress_20261215_052020/` (the directory name is in
UTC). Overall status **PASS**. It is the first run since the booking prompt was cut from
1591 to 887 words and its year rule rewritten (see
[Design Decisions](../design-decisions.md#the-booking-prompt-was-cut-by-44-and-the-language-rules-dropped)).
Every reply was a proposal or a "this room isn't available" refusal; none was a
clarifying question or a database error.

| Result | Value |
|--------|-------|
| Operations completed (of 250) | 250 (0 errored) |
| Successful bookings/modifies/cancels | 80 (32.0%) |
| Correctly-refused conflicts | 170 (68.0%) |
| Double-booking violations | 0 |
| Reservations with null status | 0 |
| Duplicate confirmation numbers | 0 |
| Bookings missing a confirmation number | 0 |
| Available nights without a price | 0 |
| Expected bookings confirmed in DB | 22 / 22 |
| Wall-clock elapsed | 69.9 s (3.58 ops/s) |
| Per-operation latency (mean / median / p95) | 11.6 s / 11.8 s / 14.0 s |

Per-operation latency here is far higher than the
[single-turn eval latency](index.md#latency-end-to-end-ms) because each stress operation
is a full propose-then-confirm round trip under 50-way concurrency against the same
`llm_concurrency` semaphore, not one turn on an idle system. It measures saturation
behavior, not the latency a guest experiences. The server logs show it directly: of a
mean 11.5 s turn, 5.3 s (46%) was spent waiting for one of the 25 semaphore slots,
the same share as the 5.1 s of 11.1 s on 2026-12-03. In the 2026-10-16 run, with 15
slots, the wait was 10.9 s of a 16.2 s turn (67%).

The high conflict rate is expected and by design. With 80% of operations targeting the
same 10 hot slots, most of them are *supposed* to lose the race. What matters is that
they lose it cleanly: a refusal a guest can understand, not a partial write or a raw
database error. The split between successes and conflicts moves from run to run with
how the random workload lands on the hot slots (92 and 158 on 2026-12-03).

Every one of the 170 conflicts lost to another guest. Replaying the operations log, each
refused booking or modification asked for at least one night that another guest held at
some point while the refused turn was running. 42 lost at confirm after a proposal (39
bookings and 3 modifications, all on hot slots), and the rest were refused before any
proposal was made. Checked only against the state when each turn finished, 15 of them
look unexplained: the nights were released by a cancel or modify that landed while the
refused turn was still running, after its search had seen them taken.

!!! note "A 2026-10-16 run failed reconciliation"
    The first of two 2026-10-16 runs reconciled 26 of 27 expected bookings. No write was wrong.
    A confirm that lost its race retired the proposal but left nothing in the thread, so
    when the guest asked again the agent told them to press a Confirm button that no
    longer existed. The harness then counted that reply as a success. Both are fixed: a
    refused confirm now writes an app-authored note into the thread, and the harness
    counts a success only when a confirm succeeded. The 2026-10-16 column in the
    table below is the rerun. See
    [Design Decisions](../design-decisions.md#a-refused-confirm-left-the-agent-pointing-at-a-dead-proposal).

!!! note "27 conflicts were flagged as suspicious"
    Reconciliation flags a conflict as *suspicious* when none of the nights it targeted
    are booked in the final database state, which can mean the agent refused a room that
    was actually available. It can also happen legitimately, when a booking was made and
    then cancelled or moved later in the same run, so the signal is informational rather
    than a failure, and the run passed reconciliation.

    None of the 27 is an over-refusal: the replay above accounts for every conflict. The
    summary's 10 detailed entries (capped by `reconcile_max_detail`) split evenly between
    two hot slots, room 808 on 2025-04-26 to 04-28 and room 326 on 2025-04-23 to 04-25.
    Room 808's shows the pattern: one guest booked it, then modified the stay to another
    room; a second guest modified into it three seconds later and later moved out too, so
    it ended free and every refusal against it in between reads as suspicious. Telling
    that apart from an over-refusal inside the harness would need the reconciliation
    pass to check nights against the state at the time of the operation rather than the
    final state. That is not implemented; the replay above was done by hand.

    The count was 89 on 2026-12-03 and 13 to 18 before 2026-10-16. It depends on how
    many hot slots end the run free, and since 2026-10-16 the harness counts any
    operation with no successful confirm as a conflict, including one where the agent
    asked a clarifying question.

### What the earlier runs show

The previous run, from 2026-08-10, is worth keeping in view because it executed
**before** the `booking_rooms_no_overlap` exclusion constraint was added on 2026-08-15.
At that point nothing but `commit_booking` and `modify_booking`'s own
`SELECT ... FOR UPDATE` locking stood between 250 contended operations and an
overlapping pair, and it recorded zero violations. Its detection query was already the
real `booking_rooms` self-join rather than the tautological `room_availability` grouping
it replaced, so that zero is meaningful.

Superseded runs' artifacts are not kept in `eval/reference_runs/`: each new run replaces the
last, on the reasoning that superseded results stay available in git history rather than
cluttering the output directory. Retrieve them with
`git show 0e2e46a^:eval/outputs/stress_20260810_011711/stress_summary.json` (2026-08-10),
`git show 6b7397f^:eval/outputs/stress_20260823_040837/stress_summary.json`
(2026-08-23), and
`git show 6b7397f:eval/outputs/stress_20260915_174520/stress_summary.json` (2026-09-15),
`git show 891779f:eval/outputs/stress_20261016_204228/stress_summary.json`
(2026-10-16),
`git show bc5b381:eval/outputs/stress_20261111_203349/stress_summary.json`
(2026-11-11), and
`git show 7d97e14:eval/reference_runs/stress_20261204_024117/stress_summary.json`
(2026-12-03).

| | 2026-08-10 | 2026-08-23 | 2026-09-15 | 2026-10-16 | 2026-11-11 | 2026-12-03 | 2026-12-14 |
|---|---|---|---|---|---|---|---|
| GiST constraint present | no | yes | yes | yes | yes | yes | yes |
| Search tool | `run_sql` | `run_sql` | `run_sql` | `search_rooms` | `search_rooms` | `search_rooms` | `search_rooms` |
| `llm_concurrency` | 15 | 15 | 15 | 15 | 25 | 25 | 25 |
| Successes | 98 (39.2%) | 88 (35.2%) | 90 (36.0%) | 91 (36.4%) | 76 (30.4%) | 92 (36.8%) | 80 (32.0%) |
| Conflicts | 152 (60.8%) | 162 (64.8%) | 160 (64.0%) | 159 (63.6%) | 174 (69.6%) | 158 (63.2%) | 170 (68.0%) |
| Errors | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Double-booking violations | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Other invariant violations | n/a | n/a | n/a | n/a | n/a | 0 | 0 |
| Reconciliation | 26 / 26 | 22 / 22 | 24 / 24 | 29 / 29 | 23 / 23 | 26 / 26 | 22 / 22 |
| Suspicious conflicts | 18 | 14 | 13 | 31 | 51 | 89 | 27 |
| Mean per-operation latency | 15.0 s | 15.5 s | 43.8 s | 16.3 s | 10.7 s | 11.2 s | 11.6 s |

The 2026-08-10 run is the stronger evidence that the application-level locking is
correct on its own. The later runs' zeros are expected rather than informative, since
the constraint now makes an overlapping pair unrepresentable regardless of what the
locking does. The success-versus-conflict split moved by up to four points between the
first four runs, which is ordinary variance in which sessions win contended slots, not a
behavioral change: the workload re-randomizes its hot targets and its operation mix each
run. The 2026-11-11 run's six-point move is the same variance: its mix had more
bookings drawing a hot slot than 2026-10-16's (142, against 115), and a hot slot can be
won only once unless a cancel frees it. The 2026-12-03 run's return to 36.8% is that
variance running the other way, and the 2026-12-14 run's 32.0% is the same again.

The 2026-09-15 run's latency was nearly three times the others' under the same workload,
concurrency, and models. With the 2026-10-16 run back at 16.3 s, that run looks like an
outlier, most likely provider-side, rather than a regression. Its cause was never
isolated. The 2026-11-11 run's drop to 10.7 s follows the semaphore wait, which fell
from 10.9 s to 4.9 s with 25 slots instead of 15, despite the moderation and injection
calls each turn now adds. The 2026-12-03 run's 11.2 s and the 2026-12-14 run's 11.6 s are within
noise of it.

## What the invariant checks mean

The stress run checks the same five invariants as the eval harness's
`eval_booking_outcome_and_invariants`, through the shared
[`eval/core/db.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/core/db.py),
and reports one count per check under `invariants` in `stress_summary.json`. The run
passes its invariants only when all five are zero.

| Summary key | Eval metric | Counts |
|---|---|---|
| `double_booking_violations` | `db_no_double_booking` | Overlapping `booking_rooms` pairs on one room |
| `null_status_count` | `db_no_null_status` | `room_availability` rows with a NULL status |
| `duplicate_confirmation_numbers` | `db_confirmation_numbers_unique` | Confirmation numbers held by more than one booking |
| `bookings_missing_confirmation_number` | `db_confirmed_bookings_have_receipt` | Non-cancelled bookings with no confirmation number |
| `available_nights_without_price` | `db_no_available_with_null_price` | `'Available'` room-nights with no price |

Stress summaries written before December 2026 report only the first two. The other
three were added when the stress test and the eval harness moved onto one shared set
of queries in `eval/core/db.py`.

### Double-booking violations

Two `booking_rooms` rows for the same room with overlapping date ranges, meaning
`commit_booking` or `modify_booking` failed to enforce mutual exclusion under load.

This is now a schema-level impossibility rather than something checked for after the
fact. `booking_rooms` carries a GiST exclusion constraint, `booking_rooms_no_overlap`
(see
[`schema.sql`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/blue_horizon/load_data/schema.sql),
applied by `setup_schema` in
[`booking_pgsql.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/blue_horizon/load_data/booking_pgsql.py)),
that Postgres enforces on every insert and update, on top of the `FOR UPDATE` locking on
`room_availability` that `commit_booking` and `modify_booking` already perform. If the
constraint is ever hit - only possible if `room_availability` and `booking_rooms` have
drifted out of sync - `write_ops` catches it and turns it into the same clean
`BookingWriteError` refusal a guest sees for any other unavailable night.

### The detection query's own history

The violation check queries `booking_rooms` directly, via the shared
[`eval/core/db.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/eval/core/db.py)
helper that the eval harness also uses.

An earlier version instead grouped `room_availability` by `(room_id, date)`. That was a
tautology: the table's own `UNIQUE` constraint makes such a group impossible to violate
regardless of what the agent did. The check could never have gone red.

The rewritten check was trusted only after being confirmed to go red against a
hand-inserted overlapping pair. That verification is now a permanent regression test in
[`tests/agents/booking/test_db_invariants.py`](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/main/tests/agents/booking/test_db_invariants.py),
which today tests the constraint's own refusal directly, since a hand-inserted
overlapping pair can no longer even be inserted. See
[the pre-constraint version](https://github.com/iannellis/Blue-Horizon-AI-Concierge/blob/e67fb9b33279219a0d4b6b8fc8a85bbb92733dfa/tests/booking/test_db_invariants.py)
for how it worked before.

That same test file separately verifies the *detection query* still works, by
temporarily dropping `booking_rooms_no_overlap` inside a transaction that always rolls
back, inserting an overlapping pair, and asserting the query flags it. The constraint is
deliberately not `DEFERRABLE`, which would have allowed an easier test at the cost of
letting overlapping rows exist transiently mid-transaction in production too.

With the constraint in place, this check is belt-and-suspenders rather than the primary
guarantee. A genuine violation is unreachable through normal writes, so it mainly serves
as an audit signal if the constraint is ever dropped or bypassed. Its passing during
normal stress and eval runs is expected to be uninformative about agent behavior.

### Null-status reservations

A `room_availability` row without a valid status field, indicating a partially-written
or corrupted booking.

### Confirmation numbers and prices

The application authors every confirmation number, so two bookings sharing one, or a
non-cancelled booking with none, means a write path skipped or repeated that step. An
`'Available'` night with no price is a night a guest could be offered but never charged
for; `cancel_booking` deliberately leaves `price` untouched, so a cancellation cannot
produce one.

### Reconciliation

Separately from the invariant checks, the harness reconciles every thread's expected
final booking against the database. In the current run, all 26 threads that ended with a
successful book or modify had that exact room and date range sitting `Booked` in the
database. A success here means the harness's confirm committed, never what the agent's
reply said, so reconciliation checks the harness's bookkeeping against the database as
much as it checks the agent.

## Failure log

`stress_failures.jsonl` holds every operation with a Python-level error, an `error`
outcome, or any `search_rooms` call that returned an error, which is not the same thing
as a connectivity failure. A correctly-refused conflict is not a
failure; a search with invalid arguments that the agent corrected on retry will still
appear there. Each operation's search calls are logged under `search_calls`.
