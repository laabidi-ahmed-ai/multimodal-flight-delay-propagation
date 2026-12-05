-- chain.sql: where the flight sits in its aircraft's chain, and the largest delay known at
-- T_pred among the EARLIER legs of that chain.
--
-- A chain = legs of one tail joined by schedule-valid links (legs.sql, chain_id / chain_pos).
-- Known delay of one earlier leg at T_pred = src/features/rotation.py known_delay_at
-- (parity-tested):
--   arrived (actual arrival <= T_pred)  -> max(DepDelay, ArrDelay), known at the actual arrival
--   in the air (actual dep. <= T_pred)  -> DepDelay, known at the actual departure
--   not left, departure time passed     -> T_pred - scheduled departure (a lower bound), at T_pred
--   (a cancelled leg never leaves: same "not left" case; its cancellation is never used)
--   not due yet / flown without DepDelay -> nothing known
--
-- Tables given by src/transform/gold.py:
--   legs  output of legs.sql;  deps  (flight_key, t_pred) of the month's hub departures
WITH me AS (
    SELECT d.flight_key, d.t_pred, l.tail, l.tail_pos, l.chain_id, l.chain_pos,
           l.sched_dep_utc, l.chain_start_dep_utc
    FROM deps AS d
    JOIN legs AS l USING (flight_key)
    WHERE d.t_pred IS NOT NULL
),
earlier AS (
    SELECT m.flight_key, m.t_pred, e.Cancelled, e.sched_dep_utc,
           e.y_DepDelay AS dep_delay, e.aux_ArrDelay AS arr_delay,
           e.sched_dep_utc + to_seconds(CAST(round(e.y_DepDelay * 60) AS BIGINT)) AS actual_dep,
           e.sched_arr_utc + to_seconds(CAST(round(e.aux_ArrDelay * 60) AS BIGINT)) AS actual_arr
    FROM me AS m
    JOIN legs AS e ON e.tail = m.tail AND e.chain_id = m.chain_id AND e.tail_pos < m.tail_pos
),
judged AS (
    SELECT e.*,
           coalesce(e.Cancelled <> 1 AND e.actual_dep <= e.t_pred, false) AS has_left,
           coalesce(e.Cancelled <> 1 AND e.dep_delay IS NOT NULL AND e.actual_arr <= e.t_pred,
                    false) AS has_landed
    FROM earlier AS e
),
per_leg AS (
    SELECT j.flight_key,
           CASE WHEN j.has_landed THEN greatest(j.dep_delay, j.arr_delay)
                WHEN j.has_left THEN j.dep_delay
                WHEN (j.Cancelled = 1 OR j.dep_delay IS NOT NULL) AND j.sched_dep_utc <= j.t_pred
                    THEN epoch(j.t_pred - j.sched_dep_utc) / 60 END AS known_delay,
           CASE WHEN j.has_landed THEN j.actual_arr
                WHEN j.has_left THEN j.actual_dep
                WHEN (j.Cancelled = 1 OR j.dep_delay IS NOT NULL) AND j.sched_dep_utc <= j.t_pred
                    THEN j.t_pred END AS known_at
    FROM judged AS j
)
SELECT m.flight_key,
       m.chain_pos AS chain_leg_number,
       epoch(m.sched_dep_utc - m.chain_start_dep_utc) / 3600 AS chain_hours,
       max(p.known_delay) AS chain_max_known_delay,
       max(p.known_at) FILTER (WHERE p.known_delay IS NOT NULL) AS ts_chain
FROM me AS m
LEFT JOIN per_leg AS p USING (flight_key)
GROUP BY m.flight_key, m.chain_pos, m.sched_dep_utc, m.chain_start_dep_utc
