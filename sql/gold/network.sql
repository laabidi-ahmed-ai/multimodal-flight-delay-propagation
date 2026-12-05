-- network.sql: the state of the origin airport at T_pred: among the flights scheduled to leave
-- it in [T_pred - $window_h, T_pred), how many there are and the share ALREADY KNOWN to be
-- >= $late_min minutes late at T_pred.
--
-- Rule = src/features/traffic.py known_late_at (parity-tested):
--   left by T_pred (scheduled + DepDelay <= T_pred) -> late if DepDelay >= $late_min
--   not left by T_pred (a cancelled flight never leaves) -> late once T_pred is at least
--   $late_min minutes past its scheduled departure
-- A flight that leaves after T_pred never counts by its real delay (leakage-prone feature:
-- tested in tests/test_gold.py). The Cancelled flag itself is never used.
--
-- Tables given by src/transform/gold.py:
--   flights  Silver flights of the month and the months around it
--   deps     (flight_key, OriginAirportID, t_pred) of the month's hub departures
WITH recent AS (
    SELECT d.flight_key, d.t_pred, f.sched_dep_utc,
           coalesce(f.Cancelled <> 1 AND f.y_DepDelay IS NOT NULL
                    AND f.sched_dep_utc + to_seconds(CAST(round(f.y_DepDelay * 60) AS BIGINT))
                        <= d.t_pred, false) AS has_left,
           f.y_DepDelay AS dep_delay
    FROM deps AS d
    JOIN flights AS f
      ON f.OriginAirportID = d.OriginAirportID
     AND f.sched_dep_utc >= d.t_pred - to_seconds(CAST(round($window_h * 3600) AS BIGINT))
     AND f.sched_dep_utc < d.t_pred
    WHERE d.t_pred IS NOT NULL
),
judged AS (
    SELECT r.flight_key,
           CASE WHEN r.has_left THEN r.dep_delay >= $late_min
                ELSE epoch(r.t_pred - r.sched_dep_utc) >= $late_min * 60 END AS known_late
    FROM recent AS r
),
per_flight AS (
    SELECT flight_key, count(*) AS n_flights, count(*) FILTER (WHERE known_late) AS n_late
    FROM judged
    GROUP BY flight_key
)
SELECT d.flight_key,
       CASE WHEN d.t_pred IS NOT NULL THEN coalesce(p.n_flights, 0) END AS net_n_flights,
       CASE WHEN d.t_pred IS NOT NULL THEN coalesce(p.n_late, 0) END AS net_n_known_late,
       p.n_late / p.n_flights AS net_late_share      -- NULL when no flight in the window
FROM deps AS d
LEFT JOIN per_flight AS p USING (flight_key)
