-- airports.sql: one row per BTS AirportID, with a time zone for EVERY airport.
--
-- WHY: Silver needs a zone for every airport a flight touches (a previous leg can come from a
-- small airport outside stations.csv), while weather and radar stay limited to the airports of
-- stations.csv (has_weather_station).
--
-- Tables given by src/transform/silver_airports.py:
--   bts_codes(airport_id, code, first_date, last_date, n_rows)  one row per airport, code, month
--   aliases(seen_code, known_code)       config airport_aliases (DJT -> PBI)
--   ap_data(code, tz)                    the airportsdata package, keyed by IATA code
--   stations(iata, icao, lat, lon)       raw/stations.csv
--   hubs(code)                           config hubs
WITH codes AS (            -- one row per (airport, code) over all months
    SELECT airport_id, code,
           min(first_date) AS first_date, max(last_date) AS last_date,
           CAST(sum(n_rows) AS BIGINT) AS n_rows     -- sum() gives a 128-bit integer
    FROM bts_codes
    GROUP BY airport_id, code
),
known AS (                 -- the code airportsdata knows: the alias target if it was renamed
    SELECT c.*, coalesce(a.known_code, c.code) AS known_code
    FROM codes AS c
    LEFT JOIN aliases AS a ON a.seen_code = c.code
),
per_airport AS (
    SELECT airport_id,
           string_agg(code, ',' ORDER BY code) AS codes,       -- e.g. 'DJT,PBI'
           arg_max(code, last_date) AS code_latest,             -- the code used most recently
           min(known_code) AS known_code,
           count(DISTINCT known_code) AS n_known_codes,         -- must be 1 (checked in Python)
           min(first_date) AS first_date, max(last_date) AS last_date,
           CAST(sum(n_rows) AS BIGINT) AS n_rows     -- sum() gives a 128-bit integer
    FROM known
    GROUP BY airport_id
)
SELECT p.airport_id,
       p.codes,
       p.code_latest,
       p.known_code AS airportsdata_code,
       ap.tz,
       s.iata AS station,                       -- stations.csv code (weather / radar files)
       s.icao,
       s.lat,
       s.lon,
       s.iata IS NOT NULL AS has_weather_station,
       p.known_code IN (SELECT code FROM hubs) AS is_hub,
       p.n_known_codes,
       p.first_date,
       p.last_date,
       p.n_rows
FROM per_airport AS p
LEFT JOIN ap_data AS ap ON ap.code = p.known_code
LEFT JOIN stations AS s ON s.iata = p.known_code
ORDER BY p.airport_id
