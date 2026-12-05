-- radar_frames.sql: the radar frames of every (flight, side) target and their Silver features.
--
-- Frame hours = src/transform/crop_radar.py radar_frame_hours (parity-tested): the newest frame
-- is the latest whole UTC hour <= T_pred - margin.radar (lag_h = 0), then the $n_frames - 1
-- hours before it. Crop key = <station>_<YYYYMMDDHH> (stations.csv code: DJT -> PBI).
-- A key that is not in Silver gets its reason in Python (load.crop_status: airport outside
-- radar / image missing on server / not in file); found = the crop exists.
-- Publication check: IEM writes almost every image shortly before its stamp, but some were
-- regenerated hours later. published_late = the national image was written after
-- cutoff = T_pred - margin.radar: the frame is then NOT used (gold.add_radar_status gives it
-- the status 'published after T_pred'). A crop without publication time (published_utc NULL)
-- is used (counted in the Gold log).
--
-- Tables given by src/transform/gold.py:
--   targets  (flight_key, side, station, t_pred)
--   radar    Silver radar features of the months around the month (with published_utc)
WITH frames AS (
    SELECT t.flight_key, t.side, t.station, k.lag_h,
           t.t_pred - to_seconds(CAST(round($margin_min * 60) AS BIGINT)) AS cutoff,
           date_trunc('hour', t.t_pred - to_seconds(CAST(round($margin_min * 60) AS BIGINT)))
               - to_hours(k.lag_h) AS hour_utc
    FROM targets AS t
    CROSS JOIN (SELECT unnest(range(CAST($n_frames AS BIGINT))) AS lag_h) AS k
    WHERE t.t_pred IS NOT NULL AND t.station IS NOT NULL
)
SELECT f.flight_key, f.side, f.station, f.lag_h, f.hour_utc,
       f.station || '_' || strftime(f.hour_utc, '%Y%m%d%H') AS crop_key,
       r.crop_key IS NOT NULL AS found,
       r.published_utc,
       coalesce(r.published_utc > f.cutoff, false) AS published_late,
       r.share_ge20, r.share_ge40, r.max_dbz_near
FROM frames AS f
LEFT JOIN radar AS r ON r.crop_key = f.station || '_' || strftime(f.hour_utc, '%Y%m%d%H')
