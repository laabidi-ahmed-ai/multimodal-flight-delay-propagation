-- metar.sql: the last METAR with valid <= cutoff (= T_pred - margin.metar) at one station, for
-- every (flight, side) target. Same rule as src/transform/parse_metar.py
-- last_metar_at_or_before (parity-tested); Silver already keeps ONE report per (station,
-- valid), so the ASOF join has no ties to break.
--
-- Only USABLE reports are used:
--   - readable (parse_ok): otherwise a failed report would blank every METAR number although
--     the report before it is fine;
--   - not FIBI ("filed but impracticable to transmit", the word FIBI in the text): such a
--     report was NOT sent on time, so its real arrival time is unknown and it may not have
--     existed at T_pred. Never an input.
-- skipped_failed / skipped_fibi say when a newer unreadable / FIBI report was passed over (a
-- report can be both); extra_age_min = how much older the METAR became (counted in the
-- data-quality report).
-- backfill: IEM backfill copies ('... IEM_GHCNH', early months only): real observations, kept
-- but flagged (they make training METARs slightly fresher than test ones).
-- A report older than $max_age_h hours at T_pred is not used (status too_old).
--
-- Tables given by src/transform/gold.py:
--   targets  (flight_key, side, station, t_pred, cutoff)   side = 'o' origin / 'd' destination
--   metar    Silver METAR rows of the needed stations around the month
WITH flagged AS (
    SELECT *, coalesce(regexp_matches(metar, '\bFIBI\b'), false) AS fibi FROM metar
),
usable AS (
    SELECT * FROM flagged WHERE parse_ok AND NOT fibi
),
last_ok AS (
    SELECT t.flight_key, t.side, t.station, t.t_pred, t.cutoff,
           m.valid, m.metar, m.wind_kt, m.gust_kt, m.vis_sm, m.ceiling_ft, m.ts_in_weather,
           m.ts_in_remarks, m.precip, m.is_special, m.maintenance
    FROM targets AS t
    ASOF LEFT JOIN usable AS m ON t.station = m.station AND t.cutoff >= m.valid
),
last_any AS (
    SELECT t.flight_key, t.side, m.valid AS any_valid
    FROM targets AS t
    ASOF LEFT JOIN metar AS m ON t.station = m.station AND t.cutoff >= m.valid
),
last_failed AS (            -- newest unreadable report <= cutoff
    SELECT t.flight_key, t.side, m.valid AS failed_valid
    FROM targets AS t
    ASOF LEFT JOIN (SELECT station, valid FROM flagged WHERE NOT parse_ok) AS m
        ON t.station = m.station AND t.cutoff >= m.valid
),
last_fibi AS (              -- newest FIBI report <= cutoff
    SELECT t.flight_key, t.side, m.valid AS fibi_valid
    FROM targets AS t
    ASOF LEFT JOIN (SELECT station, valid FROM flagged WHERE fibi) AS m
        ON t.station = m.station AND t.cutoff >= m.valid
),
judged AS (
    SELECT o.*, a.any_valid, f.failed_valid, b.fibi_valid,
           epoch(o.t_pred - o.valid) / 60 AS age_min,
           CASE WHEN o.t_pred IS NULL THEN 'no_t_pred'
                WHEN o.station IS NULL THEN 'no_weather_station'
                WHEN o.valid IS NULL THEN 'no_report'
                WHEN epoch(o.t_pred - o.valid) > $max_age_h * 3600 THEN 'too_old'
                ELSE 'ok' END AS metar_status
    FROM last_ok AS o
    JOIN last_any AS a USING (flight_key, side)
    JOIN last_failed AS f USING (flight_key, side)
    JOIN last_fibi AS b USING (flight_key, side)
)
SELECT j.flight_key, j.side, j.metar_status,
       j.metar_status = 'ok' AS metar_ok,
       -- the numbers only when the report is used; NaN-free (NULL = not given / none)
       CASE WHEN j.metar_status = 'ok' THEN j.valid END AS metar_valid,
       CASE WHEN j.metar_status = 'ok' THEN j.age_min END AS metar_age_min,
       CASE WHEN j.metar_status = 'ok' THEN j.wind_kt END AS metar_wind_kt,
       CASE WHEN j.metar_status = 'ok' THEN j.gust_kt END AS metar_gust_kt,
       CASE WHEN j.metar_status = 'ok' THEN j.vis_sm END AS metar_vis_sm,
       CASE WHEN j.metar_status = 'ok' THEN j.ceiling_ft END AS metar_ceiling_ft,
       CASE WHEN j.metar_status = 'ok' THEN j.ts_in_weather END AS metar_ts_weather,
       CASE WHEN j.metar_status = 'ok' THEN j.ts_in_remarks END AS metar_ts_remarks,
       CASE WHEN j.metar_status = 'ok' THEN j.precip END AS metar_precip,
       CASE WHEN j.metar_status = 'ok' THEN j.is_special END AS metar_is_special,
       CASE WHEN j.metar_status = 'ok' THEN j.maintenance END AS metar_maintenance,
       coalesce(j.metar_status = 'ok' AND j.metar LIKE '%IEM_GHCNH%', false) AS metar_backfill,
       -- a newer report existed but could not be read: the one before it was used
       coalesce(j.failed_valid > j.valid OR (j.failed_valid IS NOT NULL AND j.valid IS NULL),
                false) AS metar_skipped_failed,
       -- a newer FIBI report existed (arrival time unknown): the one before it was used
       coalesce(j.fibi_valid > j.valid OR (j.fibi_valid IS NOT NULL AND j.valid IS NULL),
                false) AS metar_skipped_fibi,
       epoch(j.any_valid - j.valid) / 60 AS metar_extra_age_min   -- how much older it became
FROM judged AS j
