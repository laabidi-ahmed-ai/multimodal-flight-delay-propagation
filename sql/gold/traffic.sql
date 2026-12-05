-- traffic.sql: how busy the airports are, from the SCHEDULE (known in advance).
--
-- Every scheduled row counts, cancelled flights included: counting only the flights that
-- really flew would tell the model about future cancellations (a quiet hour = many
-- cancellations). Hours are UTC hours (US zones are whole hours from UTC, so a UTC hour is
-- also one local hour).
--
-- Tables given by src/transform/gold.py:
--   flights  Silver flights of the month and the months around it (all airports)
--   deps     (flight_key, OriginAirportID, DestAirportID, sched_dep_utc, sched_arr_utc)
WITH dep_counts AS (
    SELECT OriginAirportID AS airport_id, date_trunc('hour', sched_dep_utc) AS hour,
           count(*) AS n
    FROM flights
    WHERE sched_dep_utc IS NOT NULL
    GROUP BY ALL
),
arr_counts AS (
    SELECT DestAirportID AS airport_id, date_trunc('hour', sched_arr_utc) AS hour,
           count(*) AS n
    FROM flights
    WHERE sched_arr_utc IS NOT NULL
    GROUP BY ALL
)
SELECT d.flight_key,
       -- departures from the origin in the departure hour (this flight included)
       CASE WHEN d.sched_dep_utc IS NOT NULL THEN coalesce(c0.n, 0) END AS origin_dep_1h,
       -- ... and in the hour before + the hour after (3 hours)
       CASE WHEN d.sched_dep_utc IS NOT NULL
            THEN coalesce(cm.n, 0) + coalesce(c0.n, 0) + coalesce(cp.n, 0) END AS origin_dep_3h,
       -- arrivals at the destination in the arrival hour (this flight included)
       CASE WHEN d.sched_arr_utc IS NOT NULL THEN coalesce(a.n, 0) END AS dest_arr_1h
FROM deps AS d
LEFT JOIN dep_counts AS c0
       ON c0.airport_id = d.OriginAirportID AND c0.hour = date_trunc('hour', d.sched_dep_utc)
LEFT JOIN dep_counts AS cm
       ON cm.airport_id = d.OriginAirportID
      AND cm.hour = date_trunc('hour', d.sched_dep_utc) - INTERVAL 1 HOUR
LEFT JOIN dep_counts AS cp
       ON cp.airport_id = d.OriginAirportID
      AND cp.hour = date_trunc('hour', d.sched_dep_utc) + INTERVAL 1 HOUR
LEFT JOIN arr_counts AS a
       ON a.airport_id = d.DestAirportID AND a.hour = date_trunc('hour', d.sched_arr_utc)
