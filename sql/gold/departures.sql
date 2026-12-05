-- departures.sql: one row per hub departure of the month: T_pred, airports, what the previous
-- leg tells the model at T_pred, and the labels (own delay + next leg = propagation).
--
-- Previous-leg status = src/features/rotation.py previous_leg_status_at_t_pred (parity-tested):
-- actual departure = scheduled departure + DepDelay, actual arrival = scheduled arrival + ArrDelay;
--   arrived                    actual arrival <= T_pred          -> its DepDelay and ArrDelay
--   in the air                 actual departure <= T_pred        -> its DepDelay only
--   late, still on the ground  scheduled departure <= T_pred     -> "at least X min late"
--   not due yet                T_pred < scheduled departure      -> the schedule only
--   no delay data              departure passed, DepDelay empty (a flown leg without DepDelay)
-- A CANCELLED previous leg is shown as what can be seen at T_pred: it has not left (late, still
-- on the ground / not due yet). Its cancellation itself may be decided after T_pred.
-- Values that are not allowed for a status are NULL (never filled).
--
-- Aircraft swaps: BTS Tail_Number is the aircraft that REALLY flew, not the one planned at
-- T_pred. A planned rotation never puts one aircraft on two overlapping legs, so an overlap
-- (scheduled buffer < 0) or a previous leg at another airport mostly means a swap (or a leg
-- missing from BTS), and BTS does not say when the swap was decided. So the schedule break
-- reason and the scheduled buffer of a BROKEN link are analysis only (prev_break_reason_sched,
-- buffer_min_sched -> aux_ columns); the input buffer_min exists on valid links only.
--
-- Tables given by src/transform/gold.py:
--   month_flights  Silver flights of the month, hub departures only (cancelled included)
--   legs           output of legs.sql (this month and the months around it)
--   airports       silver/airports.parquet
WITH base AS (
    SELECT f.*,
           f.sched_dep_utc - to_seconds(CAST(round($t_pred_h * 3600) AS BIGINT)) AS t_pred,
           o.station AS origin_station, o.airportsdata_code AS origin_code,
           d.station AS dest_station, d.airportsdata_code AS dest_code
    FROM month_flights AS f
    LEFT JOIN airports AS o ON o.airport_id = f.OriginAirportID
    LEFT JOIN airports AS d ON d.airport_id = f.DestAirportID
),
joined AS (
    SELECT b.*,
           l.flight_key IS NOT NULL AS placed,        -- has a tail and a UTC departure
           l.prev_key, l.prev_sched_dep_utc, l.prev_sched_arr_utc, l.prev_cancelled,
           l.prev_dep_delay, l.prev_arr_delay, l.same_airport, l.ground_h,
           l.break_reason_full, l.break_reason_sched,
           l.next_key, l.next_break_reason_full, l.next_cancelled, l.next_diverted,
           l.next_dep_delay, l.next_dep_del15, l.next_split,
           l.prev_sched_dep_utc + to_seconds(CAST(round(l.prev_dep_delay * 60) AS BIGINT))
               AS prev_actual_dep,
           l.prev_sched_arr_utc + to_seconds(CAST(round(l.prev_arr_delay * 60) AS BIGINT))
               AS prev_actual_arr
    FROM base AS b
    LEFT JOIN legs AS l USING (flight_key)
),
status AS (
    SELECT j.*,
           -- a previous leg linked by the schedule rules (the inputs may use it)
           j.placed AND j.prev_key IS NOT NULL AND j.break_reason_sched IS NULL AS has_prev,
           CASE
               WHEN NOT j.placed OR j.prev_key IS NULL THEN 'no previous leg'
               WHEN j.break_reason_sched IS NOT NULL THEN 'broken link'
               WHEN j.prev_cancelled = 1 THEN
                   CASE WHEN j.prev_sched_dep_utc <= j.t_pred THEN 'late, still on the ground'
                        ELSE 'not due yet' END
               WHEN j.prev_dep_delay IS NULL THEN
                   CASE WHEN j.t_pred < j.prev_sched_dep_utc THEN 'not due yet'
                        ELSE 'no delay data' END
               WHEN j.prev_actual_arr IS NOT NULL AND j.prev_actual_arr <= j.t_pred THEN 'arrived'
               WHEN j.prev_actual_dep <= j.t_pred THEN 'in the air'
               WHEN j.prev_sched_dep_utc <= j.t_pred THEN 'late, still on the ground'
               ELSE 'not due yet'
           END AS prev_status,
           CASE WHEN j.Cancelled = 1 THEN 'cancelled'
                WHEN j.Diverted = 1 THEN 'diverted'
                WHEN j.t_pred IS NULL THEN 'no_t_pred'
                WHEN j.y_DepDelay IS NULL THEN 'no_delay' END AS label_issue
    FROM joined AS j
),
labels AS (
    SELECT s.*,
           -- propagation label (link_rules with ALL rules: a label may use what happened)
           CASE WHEN s.label_issue IS NOT NULL THEN 'flight_not_usable'
                WHEN s.next_key IS NULL THEN 'no_next_leg'
                WHEN s.next_break_reason_full IS NOT NULL THEN 'next_link_broken'
                WHEN s.next_cancelled = 1 THEN 'next_cancelled'
                WHEN s.next_diverted = 1 THEN 'next_diverted'
                -- split embargo: a label from the next period must not train this one
                WHEN s.next_split <> s.split THEN 'split_embargo'
                WHEN s.next_dep_delay IS NULL THEN 'next_no_delay' END AS next_label_issue
    FROM status AS s
)
SELECT l.*,
       -- analysis only (aircraft-swap details, see the top): the schedule break reason of the
       -- link and the scheduled ground time of EVERY same-airport link (also when broken)
       CASE WHEN l.tail IS NULL THEN 'no_tail'
            WHEN l.sched_dep_utc IS NULL THEN 'no_departure_time'
            ELSE l.break_reason_sched END AS prev_break_reason_sched,
       CASE WHEN l.same_airport THEN l.ground_h * 60 END AS buffer_min_sched,
       -- the input: the scheduled ground time of a link valid for inputs only (NULL if broken)
       CASE WHEN l.has_prev THEN l.ground_h * 60 END AS buffer_min,
       CASE WHEN l.prev_status IN ('arrived', 'in the air') THEN l.prev_dep_delay END
           AS prev_dep_delay_known,
       CASE WHEN l.prev_status = 'arrived' THEN l.prev_arr_delay END AS prev_arr_delay_known,
       CASE WHEN l.prev_status = 'late, still on the ground'
            THEN epoch(l.t_pred - l.prev_sched_dep_utc) / 60 END AS prev_known_min_delay,
       -- the moment the previous-leg information became known (leakage test: <= T_pred)
       CASE WHEN l.prev_status = 'arrived' THEN l.prev_actual_arr
            WHEN l.prev_status = 'in the air' THEN l.prev_actual_dep
            WHEN l.prev_status = 'late, still on the ground' THEN l.t_pred END AS ts_prev,
       -- with ALL link rules (= link_rules): analysis and the reference numbers only
       l.placed AND l.break_reason_full IS NULL AS prev_link_valid_full,
       CASE WHEN l.tail IS NULL THEN 'no_tail'
            WHEN l.sched_dep_utc IS NULL THEN 'no_departure_time'
            ELSE l.break_reason_full END AS prev_break_reason_full,
       CASE WHEN NOT l.placed OR l.prev_key IS NULL THEN 'no previous leg'
            WHEN l.break_reason_full IS NOT NULL THEN 'broken link'
            ELSE l.prev_status END AS prev_status_full,
       l.label_issue IS NULL AS label_ok,
       l.next_label_issue IS NULL AS next_label_ok
FROM labels AS l
