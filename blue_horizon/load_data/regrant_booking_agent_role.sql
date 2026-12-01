-- Reapply least-privilege grants for the agent roles after
-- `blue_horizon/load_data/booking_pgsql.py` recreates the `rooms`,
-- `room_availability`, `customers`, `bookings`, `booking_rooms`, and
-- enum-type objects, or `blue_horizon/load_data/information_pgsql.py`
-- recreates `info_docs`.
--
-- Two roles, not one. This is the enforcement boundary: `bh_agent_ro` is the
-- only role the model-driven reads connect as (the booking agent's
-- `search_rooms` tool and the information agent's retrieval), and it can read
-- only tables that hold no guest data (`rooms`, `room_availability`,
-- `info_docs`, SELECT only). `bh_agent_rw` is used only by server-side
-- write_ops functions the model never touches directly.
--
-- What it does:
-- 1. Ensures both target roles can use the `public` schema.
-- 2. Re-grants USAGE on the enum types recreated by the loader.
-- 3. Removes any table/sequence privileges that exceed each role's contract.
-- 4. Grants exactly the permissions each role needs:
--      bh_agent_ro:
--        - SELECT on `public.rooms`
--        - SELECT on `public.room_availability`
--        - SELECT on `public.info_docs`, when that table exists. Each loader
--          runs this whole script, so it must not fail on a branch where the
--          information loader has not run yet.
--      bh_agent_rw:
--        - SELECT on `public.rooms`, `public.customers`
--        - SELECT, UPDATE on `public.room_availability`
--        - SELECT, INSERT, UPDATE on `public.bookings`
--        - SELECT, INSERT, UPDATE, DELETE on `public.booking_rooms` (a fully
--          cancelled room-stay is deleted, not flagged -- see
--          `write_ops.cancel_booking`)
--        - USAGE on the `customers`, `bookings`, `booking_rooms` identity
--          sequences and on the `booking_status` enum
-- 5. Sets a role-level `statement_timeout` of 10s on both roles. A role
--    default rather than a per-connection SET, so it survives PgBouncer
--    transaction pooling. It bounds every statement either role issues,
--    including every search the model drives as `bh_agent_ro`.
--    Like the grants, it lives in the branch's catalog, so a branch reset
--    carries it from Parent down to every child branch. It takes effect on
--    newly established connections only.
--
-- Usage:
-- - `blue_horizon/load_data/booking_pgsql.py`'s `reload_sql_tables()` and
--   `blue_horizon/load_data/information_pgsql.py`'s `main()` both run this
--   automatically, as their last step, against the same connection they
--   used to reload the data -- so a normal data reload can no longer leave
--   the agent roles without grants. The information loader needs the
--   booking tables to exist already, since this script grants on them too. Run it by hand only for an
--   out-of-band fix (e.g. a branch that somehow lost its grants without a
--   reload) or while debugging.
-- - Run this on the branch whose permissions you want to fix, typically
--   immediately after reloading data (a branch's *parent*, per the plan's
--   branch-discipline notes — the loader drops and recreates tables, so
--   running this against a branch that then gets reset from that parent
--   would be wasted).
-- - If your role names differ from `bh_agent_ro` / `bh_agent_rw`, change the
--   two variables below.
-- - If you grant directly to login roles instead of NOLOGIN grant roles, use
--   those login role names here instead.

DO $$
DECLARE
    ro_role text := 'bh_agent_ro';
    rw_role text := 'bh_agent_rw';
BEGIN
    -- --- Schema usage for both roles -----------------------------------
    EXECUTE format('GRANT USAGE ON SCHEMA public TO %I', ro_role);
    EXECUTE format('GRANT USAGE ON SCHEMA public TO %I', rw_role);

    -- --- Enum type usage for both roles ----------------------------------
    EXECUTE format(
        'GRANT USAGE ON TYPE '
        || 'public.room_type, '
        || 'public.room_bed_type, '
        || 'public.room_status_type, '
        || 'public.availability_status_type '
        || 'TO %I',
        ro_role
    );
    EXECUTE format(
        'GRANT USAGE ON TYPE '
        || 'public.room_type, '
        || 'public.room_bed_type, '
        || 'public.room_status_type, '
        || 'public.availability_status_type, '
        || 'public.booking_status '
        || 'TO %I',
        rw_role
    );

    -- --- bh_agent_ro: read-only, rooms/room_availability/info_docs -------
    EXECUTE format('REVOKE ALL PRIVILEGES ON TABLE public.rooms FROM %I', ro_role);
    EXECUTE format(
        'REVOKE ALL PRIVILEGES ON TABLE public.room_availability FROM %I', ro_role
    );
    EXECUTE format(
        'REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM %I', ro_role
    );
    EXECUTE format(
        'REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public FROM %I', ro_role
    );

    EXECUTE format('GRANT SELECT ON TABLE public.rooms TO %I', ro_role);
    EXECUTE format(
        'GRANT SELECT ON TABLE public.room_availability TO %I', ro_role
    );
    IF to_regclass('public.info_docs') IS NOT NULL THEN
        EXECUTE format('GRANT SELECT ON TABLE public.info_docs TO %I', ro_role);
    END IF;

    -- --- bh_agent_rw: search + booking writes -----------------------------
    EXECUTE format(
        'REVOKE ALL PRIVILEGES ON ALL TABLES IN SCHEMA public FROM %I', rw_role
    );
    EXECUTE format(
        'REVOKE ALL PRIVILEGES ON ALL SEQUENCES IN SCHEMA public FROM %I', rw_role
    );

    EXECUTE format('GRANT SELECT ON TABLE public.rooms TO %I', rw_role);
    EXECUTE format('GRANT SELECT ON TABLE public.customers TO %I', rw_role);
    EXECUTE format(
        'GRANT SELECT, UPDATE ON TABLE public.room_availability TO %I', rw_role
    );
    EXECUTE format(
        'GRANT SELECT, INSERT, UPDATE ON TABLE public.bookings TO %I', rw_role
    );
    EXECUTE format(
        'GRANT SELECT, INSERT, UPDATE, DELETE ON TABLE public.booking_rooms TO %I',
        rw_role
    );

    EXECUTE format(
        'GRANT USAGE ON SEQUENCE public.bookings_booking_id_seq TO %I', rw_role
    );
    EXECUTE format(
        'GRANT USAGE ON SEQUENCE public.booking_rooms_booking_room_id_seq TO %I',
        rw_role
    );

    -- --- Role-level session defaults (see header item 5) ------------------
    EXECUTE format('ALTER ROLE %I SET statement_timeout = %L', ro_role, '10s');
    EXECUTE format('ALTER ROLE %I SET statement_timeout = %L', rw_role, '10s');
END $$;
