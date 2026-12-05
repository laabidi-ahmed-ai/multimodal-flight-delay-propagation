-- taf_units.sql: the TAF groups in force at each target time (scheduled departure at the origin,
-- scheduled arrival at the destination) of the product Gold chose (station + product_id), for
-- the Phase 3 text model. Same "in force" rule as sql/gold/taf.sql: g_from <= target < g_until
-- (an FM time belongs to the NEW group), beyond_horizon and period_bad groups skipped. Gold
-- already checked the product was issued <= T_pred - margin.taf and covers the target (only
-- flights with taf_status = 'ok' are sent here).
--
-- One output row per (target, group in force); groups_key = the file rows of the groups in
-- force, sorted: two targets with the same groups in force share one text unit.
--
-- Tables given by src/models/units.py:
--   targets  (station, product_id, target)   distinct
--   groups   Silver taf_groups of the needed (station, product_id)
WITH in_force AS (
    SELECT t.station, t.product_id, t.target, g.file_row, g.is_base, g.ftype, g.raw,
           g.wind_dir, g.wind_vrb, g.wind_kt, g.gust_kt, g.vis_sm, g.vis_plus, g.ceiling_ft,
           g.ts, g.precip, g.prob, g.is_tempo
    FROM targets AS t
    JOIN groups AS g ON g.station = t.station AND g.product_id = t.product_id
    WHERE NOT g.beyond_horizon AND NOT g.period_bad
      AND g.g_from <= t.target AND t.target < g.g_until
),
keys AS (
    SELECT station, product_id, target,
           string_agg(CAST(file_row AS VARCHAR), '.' ORDER BY file_row) AS groups_key,
           count(*) FILTER (WHERE is_base) AS n_base
    FROM in_force
    GROUP BY station, product_id, target
)
SELECT f.*, k.groups_key, k.n_base
FROM in_force AS f
JOIN keys AS k USING (station, product_id, target)
