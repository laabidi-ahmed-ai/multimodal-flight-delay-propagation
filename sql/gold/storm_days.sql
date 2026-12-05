-- storm_days.sql: for each station and LOCAL date, was a thunderstorm reported at the airport
-- (a TS weather group in any readable METAR of that day)? Analysis only (aux_origin_storm_day,
-- for the storm-day MAE of Phase 4): it uses the whole day, so it is NEVER a model input.
-- Only a TS weather group counts, not the remark hints (CB / LTG), which also mention distant
-- or ended storms.
--
-- Tables given by src/transform/gold.py:
--   metar     Silver METAR rows of the stations around the month
--   airports  (station, tz) of the stations
SELECT m.station,
       CAST(timezone(a.tz, m.valid) AS DATE) AS local_date,
       bool_or(coalesce(m.ts_in_weather, false)) AS storm_day
FROM metar AS m
JOIN airports AS a ON a.station = m.station
WHERE m.parse_ok
GROUP BY ALL
