-- taf.sql: the latest TAF issued <= cutoff (= T_pred - margin.taf) at one station, and the
-- forecast groups in force at the target time (scheduled departure at the origin, scheduled
-- arrival at the destination), for every (flight, side) target.
--
-- Same rules as src/transform/parse_taf.py (parity-tested in tests/test_gold.py):
-- - latest_taf_at_or_before: latest issue time wins (Silver keeps one product per
--   (station, issued): no tie left);
-- - taf_groups_at: covered only if issued <= target < issued + $horizon_h AND a base group is in
--   force; a group is in force when g_from <= target < g_until (an FM time belongs to the NEW
--   group). beyond_horizon and period_bad groups are skipped (they can never match anyway).
-- A TAF is (station, product_id): one NWS bulletin can carry the TAFs of two airports.
-- NULL in a TEMPO / PROB group = "as in the base group", so min / max over the groups in force
-- ignore it; prob is NULL for TEMPO groups (no probability written).
--
-- Tables given by src/transform/gold.py:
--   targets       (flight_key, side, station, t_pred, cutoff, target)
--   products      Silver taf_products around the month
--   groups        Silver taf_groups of those products
--   taf_stations  (station) every station that has at least one TAF in Silver
WITH latest AS (
    SELECT t.*, p.product_id, p.issued, p.kind
    FROM targets AS t
    ASOF LEFT JOIN products AS p ON t.station = p.station AND t.cutoff >= p.issued
),
judged AS (
    SELECT l.*,
           coalesce(l.target >= l.issued
                    AND l.target < l.issued + to_hours(CAST($horizon_h AS BIGINT)), false)
               AS in_horizon
    FROM latest AS l
),
in_force AS (
    SELECT j.flight_key, j.side, g.is_base, g.ts, g.prob, g.wind_kt, g.gust_kt, g.vis_sm,
           g.ceiling_ft, g.precip, g.g_from
    FROM judged AS j
    JOIN groups AS g ON g.station = j.station AND g.product_id = j.product_id
    WHERE j.in_horizon AND NOT g.beyond_horizon AND NOT g.period_bad
      AND g.g_from <= j.target AND j.target < g.g_until
),
agg AS (
    SELECT flight_key, side,
           count(*) FILTER (WHERE is_base) AS n_base,
           count(*) FILTER (WHERE NOT is_base) AS n_temporary,
           -- the base group (at most one is in force: base periods follow each other)
           max(wind_kt) FILTER (WHERE is_base) AS base_wind_kt,
           max(gust_kt) FILTER (WHERE is_base) AS base_gust_kt,
           max(vis_sm) FILTER (WHERE is_base) AS base_vis_sm,
           max(ceiling_ft) FILTER (WHERE is_base) AS base_ceiling_ft,
           -- over every group in force (base + TEMPO / PROB)
           bool_or(ts) AS ts_any,
           coalesce(bool_or(ts) FILTER (WHERE is_base), false) AS ts_base,
           coalesce(max(prob) FILTER (WHERE ts), 0) AS ts_max_prob,   -- base 100, PROB 30/40
           min(vis_sm) AS vis_min,
           min(ceiling_ft) AS ceiling_min,
           max(gust_kt) AS gust_max,
           bool_or(precip) AS precip_any
    FROM in_force
    GROUP BY flight_key, side
),
status AS (
    SELECT j.*, a.* EXCLUDE (flight_key, side),
           CASE WHEN j.t_pred IS NULL THEN 'no_t_pred'
                WHEN j.station IS NULL THEN 'no_weather_station'
                WHEN j.station NOT IN (SELECT station FROM taf_stations) THEN 'no_taf_station'
                WHEN j.target IS NULL THEN 'no_target_time'
                WHEN j.product_id IS NULL THEN 'no_taf_issued_before'
                WHEN NOT j.in_horizon THEN 'beyond_24h'
                WHEN coalesce(a.n_base, 0) = 0 THEN 'no_base_group'
                ELSE 'ok' END AS taf_status
    FROM judged AS j
    LEFT JOIN agg AS a USING (flight_key, side)
)
SELECT s.flight_key, s.side, s.taf_status,
       s.taf_status = 'ok' AS taf_covered,
       s.product_id AS taf_product_id,
       s.issued AS taf_issued,                          -- the time of the input (<= cutoff)
       epoch(s.t_pred - s.issued) / 3600 AS taf_age_h,
       s.kind AS taf_kind,
       s.n_base AS taf_n_base,
       CASE WHEN s.taf_status = 'ok' THEN s.base_wind_kt END AS taf_wind_kt,
       CASE WHEN s.taf_status = 'ok' THEN s.base_gust_kt END AS taf_gust_kt,
       CASE WHEN s.taf_status = 'ok' THEN s.base_vis_sm END AS taf_vis_sm,
       CASE WHEN s.taf_status = 'ok' THEN s.base_ceiling_ft END AS taf_ceiling_ft,
       CASE WHEN s.taf_status = 'ok' THEN s.ts_any END AS taf_ts,
       CASE WHEN s.taf_status = 'ok' THEN s.ts_any AND NOT s.ts_base END AS taf_ts_temp_only,
       CASE WHEN s.taf_status = 'ok' THEN s.ts_max_prob END AS taf_ts_max_prob,
       CASE WHEN s.taf_status = 'ok' THEN s.vis_min END AS taf_vis_min,
       CASE WHEN s.taf_status = 'ok' THEN s.ceiling_min END AS taf_ceiling_min,
       CASE WHEN s.taf_status = 'ok' THEN s.gust_max END AS taf_gust_max,
       CASE WHEN s.taf_status = 'ok' THEN s.precip_any END AS taf_precip
FROM status AS s
