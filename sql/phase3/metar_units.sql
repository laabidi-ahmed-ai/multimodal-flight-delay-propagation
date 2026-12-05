-- metar_units.sql: the Silver fields and text of every METAR report a flight uses (Phase 3 text
-- model). The report is the one Gold chose: station + ts_*_metar (the report time, which the
-- Gold schema checks is <= T_pred - margin.metar). Silver keeps ONE report per (station,
-- valid), so the join gives at most one row per unit.
--
-- Tables given by src/models/units.py:
--   needed  (station, valid)   distinct reports used by the flights
--   metar   Silver METAR rows of those stations
SELECT n.station, n.valid, m.metar, m.wind_kt, m.gust_kt, m.vis_sm, m.ceiling_ft,
       m.ts_in_weather, m.ts_in_remarks, m.precip, m.is_special, m.maintenance, m.parse_ok
FROM needed AS n
LEFT JOIN metar AS m ON m.station = n.station AND m.valid = n.valid
