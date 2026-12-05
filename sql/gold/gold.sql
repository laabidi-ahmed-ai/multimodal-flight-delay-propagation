-- gold.sql: the Gold row of every hub departure = all pieces put together, with the prefixes
-- that make the model's allowlist trivial:
--   id_   identifiers (never inputs)        x_    model inputs ONLY
--   ts_   the moment each time-dependent input became known (leakage test: <= T_pred - margin)
--   y_    labels                            aux_  analysis only (never inputs)
--   label_ok / next_label_ok: which rows may be used as labels (the two label filters).
-- One row out per hub departure in (cancelled and diverted included, label_ok = False).
--
-- Tables given by src/transform/gold.py (one row per flight, or per flight and side):
--   deps (departures.sql), chain (chain.sql), traffic (traffic.sql), network (network.sql),
--   metar (metar.sql), taf (taf.sql), radar (radar_summary.sql): side 'o' / 'd'
--   calendar (day, days_to_holiday)  storm (station, local_date, storm_day)
--   events (first_day, last_day, name)
SELECT
    -- ---- identifiers ----------------------------------------------------------------------
    d.flight_key AS id_flight_key,
    d.FlightDate AS id_date,                       -- LOCAL date of departure (BTS FlightDate)
    d.Reporting_Airline AS id_airline,
    d.Flight_Number_Reporting_Airline AS id_flight_number,
    d.Origin AS id_origin,
    d.Dest AS id_dest,
    d.OriginAirportID AS id_origin_airport_id,
    d.DestAirportID AS id_dest_airport_id,
    d.tail AS id_tail,
    d.sched_dep_utc AS id_sched_dep_utc,
    d.sched_arr_utc AS id_sched_arr_utc,
    d.t_pred AS id_t_pred,
    d.split AS id_split,
    d.prev_key AS id_prev_flight_key,              -- previous leg of the tail (any link)
    ro.crop_key_lag2 AS id_o_crop_key_lag2,        -- radar crops for the image model
    ro.crop_key_lag1 AS id_o_crop_key_lag1,
    ro.crop_key_lag0 AS id_o_crop_key_lag0,
    rd.crop_key_lag2 AS id_d_crop_key_lag2,
    rd.crop_key_lag1 AS id_d_crop_key_lag1,
    rd.crop_key_lag0 AS id_d_crop_key_lag0,

    -- ---- inputs: schedule and calendar (known in advance) --------------------------------
    d.Reporting_Airline AS x_airline,
    d.origin_code AS x_origin,                     -- airportsdata code: one airport = one
    d.dest_code AS x_dest,                         --   category (DJT and PBI -> PBI)
    TRY_CAST(substr(lpad(d.CRSDepTime, 4, '0'), 1, 2) AS INTEGER) % 24 AS x_dep_hour_local,
    isodow(d.FlightDate) - 1 AS x_weekday,         -- 0 = Monday (local date)
    month(d.FlightDate) AS x_month,
    d.CRSElapsedTime AS x_crs_elapsed_min,
    d.Distance AS x_distance,
    c.days_to_holiday AS x_days_to_holiday,
    c.days_to_holiday = 0 AS x_is_holiday,

    -- ---- inputs: traffic from the schedule (cancelled flights counted) -------------------
    tr.origin_dep_1h AS x_traffic_origin_dep_1h,
    tr.origin_dep_3h AS x_traffic_origin_dep_3h,
    tr.dest_arr_1h AS x_traffic_dest_arr_1h,

    -- ---- inputs: rotation (previous leg and chain, as known at T_pred) -------------------
    -- A broken link is only 'broken link' here: its break reason and its scheduled buffer
    -- (an overlap or another airport = mostly an aircraft swap, maybe decided after T_pred)
    -- are analysis only (aux_prev_break_reason_sched, aux_buffer_min_sched).
    d.has_prev AS x_has_prev,
    d.buffer_min AS x_buffer_min,                  -- valid links only (NULL when broken)
    d.prev_status AS x_prev_status,
    d.prev_dep_delay_known AS x_prev_dep_delay,
    d.prev_arr_delay_known AS x_prev_arr_delay,
    d.prev_known_min_delay AS x_prev_known_min_delay,
    ch.chain_leg_number AS x_chain_leg_number,
    ch.chain_hours AS x_chain_hours,
    ch.chain_max_known_delay AS x_chain_max_known_delay,

    -- ---- inputs: network state of the origin at T_pred ------------------------------------
    nw.net_n_flights AS x_net_n_flights,
    nw.net_late_share AS x_net_late_share,

    -- ---- inputs: METAR (origin o, destination d) -----------------------------------------
    mo.metar_ok AS x_o_metar_ok,
    mo.metar_age_min AS x_o_metar_age_min,
    mo.metar_wind_kt AS x_o_metar_wind_kt,
    mo.metar_gust_kt AS x_o_metar_gust_kt,
    mo.metar_vis_sm AS x_o_metar_vis_sm,
    mo.metar_ceiling_ft AS x_o_metar_ceiling_ft,
    mo.metar_ts_weather AS x_o_metar_ts_weather,
    mo.metar_ts_remarks AS x_o_metar_ts_remarks,
    mo.metar_precip AS x_o_metar_precip,
    mo.metar_is_special AS x_o_metar_is_special,
    mo.metar_maintenance AS x_o_metar_maintenance,
    md.metar_ok AS x_d_metar_ok,
    md.metar_age_min AS x_d_metar_age_min,
    md.metar_wind_kt AS x_d_metar_wind_kt,
    md.metar_gust_kt AS x_d_metar_gust_kt,
    md.metar_vis_sm AS x_d_metar_vis_sm,
    md.metar_ceiling_ft AS x_d_metar_ceiling_ft,
    md.metar_ts_weather AS x_d_metar_ts_weather,
    md.metar_ts_remarks AS x_d_metar_ts_remarks,
    md.metar_precip AS x_d_metar_precip,
    md.metar_is_special AS x_d_metar_is_special,
    md.metar_maintenance AS x_d_metar_maintenance,

    -- ---- inputs: TAF (origin at scheduled departure, destination at scheduled arrival) ---
    tao.taf_covered AS x_o_taf_covered,
    CASE WHEN tao.taf_covered THEN tao.taf_age_h END AS x_o_taf_age_h,
    CASE WHEN tao.taf_covered THEN tao.taf_kind END AS x_o_taf_kind,
    tao.taf_wind_kt AS x_o_taf_wind_kt,
    tao.taf_gust_kt AS x_o_taf_gust_kt,
    tao.taf_vis_sm AS x_o_taf_vis_sm,
    tao.taf_ceiling_ft AS x_o_taf_ceiling_ft,
    tao.taf_ts AS x_o_taf_ts,
    tao.taf_ts_temp_only AS x_o_taf_ts_temp_only,
    tao.taf_ts_max_prob AS x_o_taf_ts_max_prob,
    tao.taf_vis_min AS x_o_taf_vis_min,
    tao.taf_ceiling_min AS x_o_taf_ceiling_min,
    tao.taf_gust_max AS x_o_taf_gust_max,
    tao.taf_precip AS x_o_taf_precip,
    tad.taf_covered AS x_d_taf_covered,
    CASE WHEN tad.taf_covered THEN tad.taf_age_h END AS x_d_taf_age_h,
    CASE WHEN tad.taf_covered THEN tad.taf_kind END AS x_d_taf_kind,
    tad.taf_wind_kt AS x_d_taf_wind_kt,
    tad.taf_gust_kt AS x_d_taf_gust_kt,
    tad.taf_vis_sm AS x_d_taf_vis_sm,
    tad.taf_ceiling_ft AS x_d_taf_ceiling_ft,
    tad.taf_ts AS x_d_taf_ts,
    tad.taf_ts_temp_only AS x_d_taf_ts_temp_only,
    tad.taf_ts_max_prob AS x_d_taf_ts_max_prob,
    tad.taf_vis_min AS x_d_taf_vis_min,
    tad.taf_ceiling_min AS x_d_taf_ceiling_min,
    tad.taf_gust_max AS x_d_taf_gust_max,
    tad.taf_precip AS x_d_taf_precip,

    -- ---- inputs: radar (newest frame + trend over the 3 frames; usable frames only) ------
    ro.radar_share_ge20 AS x_o_radar_share_ge20,
    ro.radar_share_ge40 AS x_o_radar_share_ge40,
    ro.radar_max_dbz_near AS x_o_radar_max_dbz_near,
    ro.radar_trend_ge40 AS x_o_radar_trend_ge40,
    coalesce(ro.radar_n_frames, 0) AS x_o_radar_n_frames,
    rd.radar_share_ge20 AS x_d_radar_share_ge20,
    rd.radar_share_ge40 AS x_d_radar_share_ge40,
    rd.radar_max_dbz_near AS x_d_radar_max_dbz_near,
    rd.radar_trend_ge40 AS x_d_radar_trend_ge40,
    coalesce(rd.radar_n_frames, 0) AS x_d_radar_n_frames,

    -- ---- when each time-dependent input became known (all <= T_pred - margin) ------------
    d.ts_prev AS ts_prev,
    ch.ts_chain AS ts_chain,
    CASE WHEN nw.net_n_flights IS NOT NULL THEN d.t_pred END AS ts_network,
    mo.metar_valid AS ts_o_metar,
    md.metar_valid AS ts_d_metar,
    CASE WHEN tao.taf_covered THEN tao.taf_issued END AS ts_o_taf,
    CASE WHEN tad.taf_covered THEN tad.taf_issued END AS ts_d_taf,
    ro.ts_radar AS ts_o_radar,                     -- publication time of the newest usable
    rd.ts_radar AS ts_d_radar,                     --   frame (radar_summary.sql)

    -- ---- labels -----------------------------------------------------------------------------
    d.y_DepDelay AS y_dep_delay,
    d.y_DepDel15 AS y_dep_del15,
    -- NULL unless next_label_ok: the split embargo must not be undone by accident
    CASE WHEN d.next_label_ok THEN d.next_dep_delay END AS y_next_dep_delay,
    CASE WHEN d.next_label_ok THEN d.next_dep_del15 END AS y_next_dep_del15,
    d.label_ok,
    d.next_label_ok,

    -- ---- analysis only ------------------------------------------------------------------------
    d.time_quality AS aux_time_quality,
    d.Cancelled AS aux_cancelled,
    d.Diverted AS aux_diverted,
    d.label_issue AS aux_label_issue,
    d.next_label_issue AS aux_next_label_issue,
    d.next_key AS aux_next_flight_key,
    d.prev_link_valid_full AS aux_prev_link_valid_full,
    d.prev_break_reason_full AS aux_prev_break_reason_full,
    d.prev_status_full AS aux_prev_status_full,
    d.prev_break_reason_sched AS aux_prev_break_reason_sched,  -- schedule rules (aircraft swaps)
    d.buffer_min_sched AS aux_buffer_min_sched,    -- every same-airport link, broken ones too
    d.aux_ArrDelay, d.aux_ArrDel15, d.aux_DepTime, d.aux_ArrTime, d.aux_TaxiOut,
    d.aux_WheelsOff, d.aux_CarrierDelay, d.aux_WeatherDelay, d.aux_NASDelay,
    d.aux_SecurityDelay, d.aux_LateAircraftDelay, d.aux_CancellationCode,
    nw.net_n_known_late AS aux_net_n_known_late,
    mo.metar_status AS aux_o_metar_status,
    md.metar_status AS aux_d_metar_status,
    mo.metar_backfill AS aux_o_metar_backfill,
    md.metar_backfill AS aux_d_metar_backfill,
    mo.metar_skipped_failed AS aux_o_metar_skipped_failed,
    md.metar_skipped_failed AS aux_d_metar_skipped_failed,
    mo.metar_skipped_fibi AS aux_o_metar_skipped_fibi,       -- newer FIBI report passed over
    md.metar_skipped_fibi AS aux_d_metar_skipped_fibi,
    mo.metar_extra_age_min AS aux_o_metar_extra_age_min,
    md.metar_extra_age_min AS aux_d_metar_extra_age_min,
    tao.taf_status AS aux_o_taf_status,
    tad.taf_status AS aux_d_taf_status,
    tao.taf_product_id AS aux_o_taf_product_id,
    tad.taf_product_id AS aux_d_taf_product_id,
    ro.radar_status_lag0 AS aux_o_radar_status_lag0,
    ro.radar_status_lag1 AS aux_o_radar_status_lag1,
    ro.radar_status_lag2 AS aux_o_radar_status_lag2,
    rd.radar_status_lag0 AS aux_d_radar_status_lag0,
    rd.radar_status_lag1 AS aux_d_radar_status_lag1,
    rd.radar_status_lag2 AS aux_d_radar_status_lag2,
    coalesce(st.storm_day, false) AS aux_origin_storm_day,
    ev.name AS aux_event_day
FROM deps AS d
LEFT JOIN chain AS ch USING (flight_key)
LEFT JOIN traffic AS tr USING (flight_key)
LEFT JOIN network AS nw USING (flight_key)
LEFT JOIN metar AS mo ON mo.flight_key = d.flight_key AND mo.side = 'o'
LEFT JOIN metar AS md ON md.flight_key = d.flight_key AND md.side = 'd'
LEFT JOIN taf AS tao ON tao.flight_key = d.flight_key AND tao.side = 'o'
LEFT JOIN taf AS tad ON tad.flight_key = d.flight_key AND tad.side = 'd'
LEFT JOIN radar AS ro ON ro.flight_key = d.flight_key AND ro.side = 'o'
LEFT JOIN radar AS rd ON rd.flight_key = d.flight_key AND rd.side = 'd'
LEFT JOIN calendar AS c ON c.day = d.FlightDate
LEFT JOIN storm AS st ON st.station = d.origin_station
                     AND st.local_date = CAST(d.FlightDate AS DATE)
LEFT JOIN events AS ev ON d.FlightDate BETWEEN ev.first_day AND ev.last_day
ORDER BY d.sched_dep_utc NULLS LAST, d.flight_key
