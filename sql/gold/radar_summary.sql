-- radar_summary.sql: one row per (flight, side) from its radar frames.
--
-- Only USABLE frames give numbers: status = 'ok' (crop found AND image written at or before
-- T_pred - margin.radar). A frame 'published after T_pred' counts exactly like a missing one.
-- Newest frame (lag 0): share of pixels >= 20 / >= 40 dBZ (in %, 0-100) and max dBZ near the
-- airport (-35 = clear sky, NULL = no usable image). trend = share >= 40 of the newest frame
-- minus that of the oldest frame (NULL if either is not usable). n_frames = usable frames with
-- an image. ts_radar = publication time of the newest usable frame (its hour if the
-- publication time is unknown); NULL when no frame is usable.
-- The crop keys and the status of every frame are kept for the Phase 3 image model.
--
-- Table given by src/transform/gold.py:
--   frames  output of radar_frames.sql + status (gold.add_radar_status)
SELECT flight_key, side,
       arg_min(coalesce(published_utc, hour_utc), lag_h) FILTER (WHERE status = 'ok')
           AS ts_radar,
       max(share_ge20) FILTER (WHERE lag_h = 0 AND status = 'ok') AS radar_share_ge20,
       max(share_ge40) FILTER (WHERE lag_h = 0 AND status = 'ok') AS radar_share_ge40,
       max(max_dbz_near) FILTER (WHERE lag_h = 0 AND status = 'ok') AS radar_max_dbz_near,
       max(share_ge40) FILTER (WHERE lag_h = 0 AND status = 'ok')
           - max(share_ge40) FILTER (WHERE lag_h = $n_frames - 1 AND status = 'ok')
           AS radar_trend_ge40,
       count(*) FILTER (WHERE status = 'ok' AND share_ge40 IS NOT NULL) AS radar_n_frames,
       max(crop_key) FILTER (WHERE lag_h = 0) AS crop_key_lag0,
       max(crop_key) FILTER (WHERE lag_h = 1) AS crop_key_lag1,
       max(crop_key) FILTER (WHERE lag_h = 2) AS crop_key_lag2,
       max(status) FILTER (WHERE lag_h = 0) AS radar_status_lag0,
       max(status) FILTER (WHERE lag_h = 1) AS radar_status_lag1,
       max(status) FILTER (WHERE lag_h = 2) AS radar_status_lag2
FROM frames
GROUP BY flight_key, side
