-- taf_products.sql: one row per TAF product, and which one is kept per (station, issue time).
--
-- Rule (the tie rule of src/transform/parse_taf.py latest_taf_at_or_before): when two products
-- share an issue time, the highest product_id wins (its suffix: a correction -CCA sorts after
-- the amendment -AAA it corrects). Parity-tested in tests/test_silver.py.
--
-- A product is identified by (station, product_id): one NWS bulletin can carry the TAFs of
-- several airports under one product_id.
--
-- Table given by src/transform/silver_taf.py:
--   taf_raw(station, icao, iem_station, issued, product_id, ftype, fx_valid, fx_valid_end,
--           raw, file_row, ...)   one row per forecast group
WITH per_product AS (
    SELECT station, icao, issued, product_id,
           min(iem_station) AS iem_station,       -- KPBI or KDJT for Palm Beach
           count(*) AS n_groups
    FROM taf_raw
    GROUP BY station, icao, issued, product_id
)
SELECT p.*,
       count(*) OVER (PARTITION BY p.station, p.issued) AS n_products_at_issue,
       row_number() OVER (PARTITION BY p.station, p.issued ORDER BY p.product_id DESC) = 1
           AS keep
FROM per_product AS p
ORDER BY p.station, p.issued, p.product_id
