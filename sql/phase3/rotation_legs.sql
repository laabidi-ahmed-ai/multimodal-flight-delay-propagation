-- rotation_legs.sql: the aircraft's EARLIER legs in the current chain of every flight, as
-- known at its T_pred (Phase 3 step 3.4, the input of the rotation GRU). One row per (flight,
-- earlier leg); at most $max_legs legs per flight, the newest ones, numbered oldest first.
--
-- The chain is the one of Gold: `legs` is the output of sql/gold/legs.sql (schedule rules
-- only, link_rules_at_t_pred, same threshold), so a chain never crosses a broken link and a
-- flight whose previous link is broken (x_has_prev = False) has no earlier leg at all. No
-- break reason and no scheduled buffer of a broken link appear here (aircraft-swap rule,
-- docs/project_plan.md section 23): every ground time below is the one of a VALID link.
--
-- What each earlier leg tells the model at T_pred (same rules as departures.sql /
-- src/features/rotation.py previous_leg_status_at_t_pred, and chain.sql / known_delay_at):
-- actual departure = scheduled departure + DepDelay, actual arrival = scheduled arrival +
-- ArrDelay;
--   arrived                    actual arrival <= T_pred         -> its DepDelay and ArrDelay
--   in the air                 actual departure <= T_pred       -> its DepDelay only
--   late, still on the ground  scheduled departure <= T_pred    -> "at least X min late"
--   not due yet                T_pred < scheduled departure     -> the schedule only
--   no delay data              departure passed, DepDelay empty
-- A CANCELLED leg is a leg that has not left (late, still on the ground / not due yet); a
-- DIVERTED leg has no ArrDelay, so it is never "arrived". The Cancelled / Diverted flags are
-- never an input. A value not allowed for a status is NULL (never filled). Each known value
-- keeps the moment it became known (ts_*): the check is ts_* <= T_pred. The schedule columns
-- (ground time, duration, hours before T_pred, airports) are known in advance.
--
-- Tables given by src/models/rotation.py:
--   legs      sql/gold/legs.sql on the Silver flights of M-1, M, M+1 (test months never read)
--   deps      (flight_key, t_pred) of the label_ok flights of month M (from Gold)
--   airports  (airport_id, code): silver/airports.parquet airportsdata_code (as Gold x_origin)
WITH me AS (
    SELECT d.flight_key, d.t_pred, l.tail, l.tail_pos, l.chain_id,
           l.chain_pos - 1 AS n_earlier,              -- earlier legs in the chain (no cap)
           l.ground_h AS own_ground_h                 -- ground time before this flight
    FROM deps AS d
    JOIN legs AS l USING (flight_key)
),
earlier AS (
    SELECT m.flight_key, m.t_pred, m.n_earlier,
           e.flight_key AS leg_flight_key, e.tail_pos,
           e.OriginAirportID, e.DestAirportID, e.sched_dep_utc, e.sched_arr_utc,
           e.Cancelled, e.y_DepDelay AS dep_delay, e.aux_ArrDelay AS arr_delay,
           -- ground time AFTER this leg = the link to the next leg of the chain (its ground_h);
           -- for the newest earlier leg, the next leg is the flight itself
           CASE WHEN lead(e.tail_pos) OVER w IS NULL THEN m.own_ground_h
                ELSE lead(e.ground_h) OVER w END AS ground_after_h,
           row_number() OVER (PARTITION BY m.flight_key ORDER BY e.tail_pos DESC) AS from_newest,
           e.sched_dep_utc + to_seconds(CAST(round(e.y_DepDelay * 60) AS BIGINT)) AS actual_dep,
           e.sched_arr_utc + to_seconds(CAST(round(e.aux_ArrDelay * 60) AS BIGINT)) AS actual_arr
    FROM me AS m
    JOIN legs AS e ON e.tail = m.tail AND e.chain_id = m.chain_id AND e.tail_pos < m.tail_pos
    WINDOW w AS (PARTITION BY m.flight_key ORDER BY e.tail_pos)
),
kept AS (
    SELECT * FROM earlier WHERE from_newest <= $max_legs
),
status AS (
    SELECT k.*,
           CASE
               WHEN k.Cancelled = 1 THEN
                   CASE WHEN k.sched_dep_utc <= k.t_pred THEN 'late, still on the ground'
                        ELSE 'not due yet' END
               WHEN k.dep_delay IS NULL THEN
                   CASE WHEN k.t_pred < k.sched_dep_utc THEN 'not due yet'
                        ELSE 'no delay data' END
               WHEN k.actual_arr IS NOT NULL AND k.actual_arr <= k.t_pred THEN 'arrived'
               WHEN k.actual_dep <= k.t_pred THEN 'in the air'
               WHEN k.sched_dep_utc <= k.t_pred THEN 'late, still on the ground'
               ELSE 'not due yet'
           END AS leg_status
    FROM kept AS k
)
SELECT s.flight_key AS id_flight_key,
       s.t_pred,
       s.n_earlier,
       CAST(least(s.n_earlier, $max_legs) - s.from_newest + 1 AS INTEGER) AS seq_pos,  -- 1 = oldest
       s.leg_flight_key,
       s.leg_status,
       CASE WHEN s.leg_status IN ('arrived', 'in the air') THEN s.dep_delay END AS dep_delay,
       CASE WHEN s.leg_status = 'arrived' THEN s.arr_delay END AS arr_delay,
       CASE WHEN s.leg_status = 'late, still on the ground'
            THEN epoch(s.t_pred - s.sched_dep_utc) / 60 END AS known_min_delay,
       s.ground_after_h * 60 AS ground_after_min,
       epoch(s.sched_arr_utc - s.sched_dep_utc) / 60 AS sched_duration_min,
       epoch(s.t_pred - s.sched_dep_utc) / 3600 AS hours_before_t_pred,
       o.code AS origin,
       d.code AS dest,
       -- the moment each value became known (leakage check: <= T_pred)
       CASE WHEN s.leg_status = 'arrived' THEN s.actual_arr
            WHEN s.leg_status = 'in the air' THEN s.actual_dep
            WHEN s.leg_status = 'late, still on the ground' THEN s.t_pred END AS ts_status,
       CASE WHEN s.leg_status IN ('arrived', 'in the air') THEN s.actual_dep END AS ts_dep_delay,
       CASE WHEN s.leg_status = 'arrived' THEN s.actual_arr END AS ts_arr_delay,
       CASE WHEN s.leg_status = 'late, still on the ground' THEN s.t_pred END
           AS ts_known_min_delay
FROM status AS s
LEFT JOIN airports AS o ON o.airport_id = s.OriginAirportID
LEFT JOIN airports AS d ON d.airport_id = s.DestAirportID
ORDER BY s.flight_key, seq_pos
