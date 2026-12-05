-- taf_groups.sql: the period [g_from, g_until) covered by every group of the kept TAF products.
--
-- Same rule as src/transform/parse_taf.py taf_groups_in_order (parity-tested in
-- tests/test_silver.py):
-- - a base group (Observation / Forecast = FM) lasts until the next base group of the same TAF
--   starts; the last one until issue time + $horizon_h hours (its end is not in the file);
-- - a TEMPO / PROB group keeps [fx_valid, fx_valid_end) (end already rebuilt in Python when
--   IEM misread it, see rebuild_group_end).
-- Ties at the same start time are broken by file order (file_row), like the stable sort there.
-- beyond_horizon: the group starts at or after issue + $horizon_h (30 h TAFs): it is never
-- used (taf_groups_at says "not covered"); a last base group then has g_until < g_from.
--
-- Table given by src/transform/silver_taf.py:
--   taf_kept(station, product_id, issued, is_base, fx_valid, fx_valid_end, file_row, ...)
-- A TAF = (station, product_id): one NWS bulletin can hold the TAFs of several airports under
-- ONE product_id (e.g. ...-TAFAUS-AAA is also the id of a SAT forecast).
WITH next_base AS (
    SELECT station, product_id, file_row,
           lead(fx_valid) OVER (PARTITION BY station, product_id ORDER BY fx_valid, file_row)
               AS next_base_from
    FROM taf_kept
    WHERE is_base
)
SELECT g.*,
       g.fx_valid AS g_from,
       CASE WHEN g.is_base
            THEN coalesce(n.next_base_from, g.issued + to_hours(CAST($horizon_h AS BIGINT)))
            ELSE g.fx_valid_end END AS g_until,
       g.fx_valid >= g.issued + to_hours(CAST($horizon_h AS BIGINT)) AS beyond_horizon
FROM taf_kept AS g
LEFT JOIN next_base AS n USING (station, product_id, file_row)
ORDER BY g.station, g.issued, g.product_id, g.fx_valid, g.is_base DESC, g.file_row
