-- metar_dedupe.sql: choose ONE report per (station, valid) and say why each other one is dropped.
--
-- WHY in Silver: DuckDB's ASOF join (Gold) picks an arbitrary row when two reports share the
-- same time, so the choice must be made here, with a rule and a count.
-- Rule, in this order: a short AUTO ... MADISHF copy loses to a full report; then a corrected
-- report (COR) wins; then the longest text wins; then the first row of the file.
--
-- Table given by src/transform/silver_metar.py: metar_flagged (output of metar_flags.sql).
WITH ranked AS (
    SELECT f.*,
           count(*) OVER same_time AS n_same_time,
           row_number() OVER (same_time ORDER BY f.is_madishf ASC, f.is_cor DESC,
                                         length(f.metar) DESC NULLS LAST, f.file_row) AS pick_order
    FROM metar_flagged AS f
    WINDOW same_time AS (PARTITION BY f.station, f.valid)
),
winner AS (                -- the report kept at each time
    SELECT station, valid, is_madishf AS w_madishf, is_cor AS w_cor,
           length(metar) AS w_length, metar AS w_metar
    FROM ranked
    WHERE pick_order = 1
)
SELECT r.* EXCLUDE (pick_order),
       r.pick_order = 1 AS keep,
       -- the FIRST rule that separates this row from the kept one
       CASE WHEN r.pick_order = 1 THEN NULL
            WHEN r.is_madishf AND NOT w.w_madishf THEN 'madishf_copy'
            WHEN w.w_cor AND NOT r.is_cor THEN 'cor_preferred'
            WHEN length(r.metar) < w.w_length THEN 'shorter_text'
            WHEN r.metar = w.w_metar THEN 'exact_repeat'
            ELSE 'same_length_first_kept' END AS drop_reason
FROM ranked AS r
JOIN winner AS w USING (station, valid)
ORDER BY r.station, r.valid, r.pick_order
