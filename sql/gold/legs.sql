-- legs.sql: previous / next leg of every aircraft, the broken-chain rules and the chains.
--
-- Same rules as src/features/rotation.py (parity-tested in tests/test_gold.py):
-- - neighbour_legs: legs with a tail and a UTC departure, ordered by scheduled UTC departure
--   ACROSS days (red-eyes stay linked); ties by scheduled arrival, then file order;
-- - link_rules: airport mismatch (AirportIDs), previous leg cancelled, previous leg diverted,
--   ground time > $threshold_h, ground time < $min_ground_min (or negative), ground time
--   unknown. break_reason_full = the first broken rule, in that order (aux_ columns, LABEL);
-- - link_rules_at_t_pred: the SCHEDULE rules only (no cancelled / diverted: those can happen
--   after T_pred). break_reason_sched decides the model inputs and the chains.
-- A chain = consecutive legs of one tail joined by schedule-valid links (chain_id counts the
-- breaks so far; chain_pos = 1 for the first leg of a chain).
-- The next leg's link is the next leg's own "previous link" (lead of its columns): one
-- definition of the rules for both directions.
--
-- Table given by src/transform/gold.py:
--   flights   Silver flights of the month AND the months before / after (all airports), with
--             row_order (global file order: tie-breaker, like the stable sort of pandas)
WITH placed AS (
    SELECT f.flight_key, f.tail, f.OriginAirportID, f.DestAirportID, f.sched_dep_utc,
           f.sched_arr_utc, f.Cancelled, f.Diverted, f.y_DepDelay, f.y_DepDel15,
           f.aux_ArrDelay, f.split, f.row_order,
           row_number() OVER w AS tail_pos,
           lag(f.flight_key) OVER w AS prev_key,
           lag(f.DestAirportID) OVER w AS prev_dest_id,
           lag(f.sched_dep_utc) OVER w AS prev_sched_dep_utc,
           lag(f.sched_arr_utc) OVER w AS prev_sched_arr_utc,
           lag(f.Cancelled) OVER w AS prev_cancelled,
           lag(f.Diverted) OVER w AS prev_diverted,
           lag(f.y_DepDelay) OVER w AS prev_dep_delay,
           lag(f.aux_ArrDelay) OVER w AS prev_arr_delay
    FROM flights AS f
    WHERE f.tail IS NOT NULL AND f.sched_dep_utc IS NOT NULL
    WINDOW w AS (PARTITION BY f.tail
                 ORDER BY f.sched_dep_utc, f.sched_arr_utc NULLS LAST, f.row_order)
),
ground AS (
    SELECT p.*,
           p.prev_key IS NOT NULL AND p.prev_dest_id = p.OriginAirportID AS same_airport,
           -- scheduled ground time in hours; NULL when the airports differ (no meaning then)
           CASE WHEN p.prev_dest_id = p.OriginAirportID
                THEN epoch(p.sched_dep_utc - p.prev_sched_arr_utc) / 3600 END AS ground_h
    FROM placed AS p
),
rules AS (
    -- each rule is TRUE when it BREAKS the link (comparisons with NULL count as FALSE)
    SELECT g.*,
           g.prev_key IS NOT NULL AND NOT g.same_airport AS r_airport_mismatch,
           coalesce(g.prev_cancelled = 1, false) AS r_prev_cancelled,
           coalesce(g.prev_diverted = 1, false) AS r_prev_diverted,
           coalesce(g.ground_h > $threshold_h, false) AS r_ground_too_long,
           coalesce(g.ground_h < $min_ground_min / 60, false) AS r_ground_too_short,
           g.same_airport AND g.ground_h IS NULL AS r_ground_unknown
    FROM ground AS g
),
links AS (
    SELECT r.*,
           CASE WHEN r.prev_key IS NULL THEN 'no_previous_leg'
                WHEN r.r_airport_mismatch THEN 'airport_mismatch'
                WHEN r.r_prev_cancelled THEN 'prev_cancelled'
                WHEN r.r_prev_diverted THEN 'prev_diverted'
                WHEN r.r_ground_too_long THEN 'ground_too_long'
                WHEN r.r_ground_too_short THEN 'ground_too_short'
                WHEN r.r_ground_unknown THEN 'ground_unknown' END AS break_reason_full,
           CASE WHEN r.prev_key IS NULL THEN 'no_previous_leg'
                WHEN r.r_airport_mismatch THEN 'airport_mismatch'
                WHEN r.r_ground_too_long THEN 'ground_too_long'
                WHEN r.r_ground_too_short THEN 'ground_too_short'
                WHEN r.r_ground_unknown THEN 'ground_unknown' END AS break_reason_sched
    FROM rules AS r
),
chains AS (
    SELECT l.*,
           sum(CASE WHEN l.break_reason_sched IS NULL THEN 0 ELSE 1 END)
               OVER (PARTITION BY l.tail ORDER BY l.tail_pos
                     ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS chain_id
    FROM links AS l
)
SELECT c.*,
       row_number() OVER ch AS chain_pos,
       first_value(c.sched_dep_utc) OVER ch AS chain_start_dep_utc,
       lead(c.flight_key) OVER t AS next_key,
       lead(c.break_reason_full) OVER t AS next_break_reason_full,
       lead(c.Cancelled) OVER t AS next_cancelled,
       lead(c.Diverted) OVER t AS next_diverted,
       lead(c.y_DepDelay) OVER t AS next_dep_delay,
       lead(c.y_DepDel15) OVER t AS next_dep_del15,
       lead(c.split) OVER t AS next_split
FROM chains AS c
WINDOW t AS (PARTITION BY c.tail ORDER BY c.tail_pos),
       ch AS (PARTITION BY c.tail, c.chain_id ORDER BY c.tail_pos)
