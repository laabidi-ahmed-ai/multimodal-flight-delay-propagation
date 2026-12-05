-- flights.sql: the final Silver columns of one BTS month (one row per BTS row: nothing dropped).
--
-- Tables given by src/transform/silver_flights.py:
--   bts       raw BTS columns + what Python computed with src/transform/to_utc.py:
--             src_row, sched_dep_utc, sched_arr_utc, dep_time_issue, duration_issue,
--             arr_day_shift, arr_diff_min (arrival cross-check)
--   airports  silver/airports.parquet (airport_id, is_hub)
--   splits    (split, first_day, last_day) from config split
WITH checked AS (
    SELECT b.*,
           -- Three states, so that "not checked" can never look like "fine":
           -- not_checkable = no arrival to compare, or CRSArrTime is not a valid clock text.
           CASE WHEN b.sched_arr_utc IS NULL OR b.arr_diff_min IS NULL THEN 'not_checkable'
                WHEN b.arr_diff_min = 0 AND b.arr_day_shift BETWEEN -1 AND 1 THEN 'ok'
                ELSE 'inconsistent' END AS sched_inconsistent
    FROM bts AS b
)
SELECT
    -- One id per flight. Date, airline, number and origin alone are not unique (one flight
    -- number can leave the same airport twice a day), so Dest and CRSDepTime are added.
    -- A missing part stays empty (BTS has a flown row without a flight number).
    strftime(c.FlightDate, '%Y-%m-%d') || '|' || c.Reporting_Airline || '|'
        || coalesce(CAST(c.Flight_Number_Reporting_Airline AS VARCHAR), '') || '|'
        || c.Origin || '|' || c.Dest || '|' || coalesce(c.CRSDepTime, '') AS flight_key,
    c.FlightDate,
    c.Reporting_Airline,
    c.Flight_Number_Reporting_Airline,
    -- Tail number: spaces removed, upper case ('n346FR' -> 'N346FR'), empty -> missing.
    nullif(upper(trim(c.Tail_Number)), '') AS tail,
    c.Tail_Number AS tail_raw,
    c.Origin,
    c.Dest,
    c.OriginAirportID,
    c.DestAirportID,
    -- Schedule and status (known in advance, or the row's status): names unchanged.
    c.CRSDepTime,
    c.CRSArrTime,
    c.CRSElapsedTime,
    c.Distance,
    c.Cancelled,
    c.Diverted,
    c.sched_dep_utc,
    c.sched_arr_utc,
    c.dep_time_issue,
    c.duration_issue,
    c.sched_inconsistent,
    -- One summary column; the FIRST problem in this order wins (most serious first).
    -- (A departure or duration problem leaves no arrival, so sched_inconsistent is then
    -- 'not_checkable'; the cause is shown instead.)
    CASE WHEN c.dep_time_issue = 'invalid' THEN 'invalid'
         WHEN c.dep_time_issue = 'no_time_zone' THEN 'no_time_zone'
         WHEN c.dep_time_issue IN ('dst_ambiguous', 'dst_nonexistent') THEN c.dep_time_issue
         WHEN c.duration_issue = 'invalid_duration' THEN 'invalid_duration'
         WHEN c.sched_inconsistent = 'inconsistent' THEN 'sched_inconsistent'
         -- departure and duration fine, but CRSArrTime could not be compared
         WHEN c.sched_inconsistent = 'not_checkable' THEN 'sched_not_checkable'
         ELSE 'ok' END AS time_quality,
    coalesce(o.is_hub, false) AS is_hub_departure,
    s.split,
    -- Labels (y_) and analysis-only columns (aux_): known only AFTER the flight, so the
    -- prefix keeps them from ever being used as model inputs by accident (Golden rule 2).
    c.DepDelay AS y_DepDelay,
    c.DepDel15 AS y_DepDel15,
    c.ArrDelay AS aux_ArrDelay,
    c.ArrDel15 AS aux_ArrDel15,
    c.DepTime AS aux_DepTime,
    c.ArrTime AS aux_ArrTime,
    c.TaxiOut AS aux_TaxiOut,
    c.WheelsOff AS aux_WheelsOff,
    c.CarrierDelay AS aux_CarrierDelay,
    c.WeatherDelay AS aux_WeatherDelay,
    c.NASDelay AS aux_NASDelay,
    c.SecurityDelay AS aux_SecurityDelay,
    c.LateAircraftDelay AS aux_LateAircraftDelay,
    c.CancellationCode AS aux_CancellationCode,
    c.src_row                                    -- row number in the BTS file (traceability)
FROM checked AS c
LEFT JOIN airports AS o ON o.airport_id = c.OriginAirportID
LEFT JOIN splits AS s ON c.FlightDate BETWEEN s.first_day AND s.last_day
ORDER BY c.src_row
