-- metar_flags.sql: flags of every raw METAR row of one station (no row removed here).
--
-- Table given by src/transform/silver_metar.py:
--   metar_raw(station, iem_id, valid TIMESTAMPTZ, metar, file_row)
-- (the connection's time zone is UTC: minute(valid) is the UTC minute)
WITH minutes AS (
    SELECT station, minute(valid) AS minute, count(*) AS n
    FROM metar_raw
    GROUP BY station, minute(valid)
),
routine AS (               -- routine minute = the minute seen most often in the station's file
    SELECT station, minute AS routine_minute
    FROM minutes
    QUALIFY row_number() OVER (PARTITION BY station ORDER BY n DESC, minute) = 1
)
SELECT m.*,
       -- corrected report: the separate word COR (\b = word border)
       regexp_matches(m.metar, '\bCOR\b') AS is_cor,
       -- maintenance needed: a separate '$' token (usually the last one; military stations
       -- write it before 'COR 2257'). Keep the report, just flag it.
       regexp_matches(m.metar, '(^|\s)\$(\s|$)') AS maintenance,
       -- short automatic copy sent next to the full report (e.g. ATL: 'AUTO ... MADISHF')
       regexp_matches(m.metar, '\bAUTO\b') AND regexp_matches(m.metar, '\bMADISHF\b')
           AS is_madishf,
       -- special report (SPECI): issued at another minute than the routine hourly one
       minute(m.valid) <> r.routine_minute AS is_special,
       r.routine_minute
FROM metar_raw AS m
JOIN routine AS r USING (station)
