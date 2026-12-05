"""Silver table silver/metar/<IATA>.parquet: one report per (station, time), flagged and parsed.

Steps for one station (stations.csv code, e.g. ATL; the IEM id is kept in iem_id):
1. read every row of raw/metar/<IATA>.csv (load.read_metar);
2. SQL flags (sql/silver/metar_flags.sql): is_cor, maintenance ($), is_madishf, is_special;
3. SQL dedupe (sql/silver/metar_dedupe.sql): one row per time, each dropped row counted
   with its reason;
4. Python: numbers from parse_metar_features (src/transform/parse_metar.py, reused as is);
5. pandera schema + Parquet + JSON log.
"""
from __future__ import annotations

import pandas as pd

from src.transform import load
from src.transform.parse_metar import parse_metar_features
from src.transform.schemas import METAR, validate
from src.transform.silver_io import (
    ALL_TIME,
    Timer,
    connect,
    run_sql,
    silver_dir,
    value_counts,
    write_log,
    write_parquet,
)

BOOL_FEATURES = ["ts_in_weather", "ts_in_remarks", "thunderstorm", "precip"]
OUT_COLS = ["station", "iem_id", "valid", "metar", "is_cor", "maintenance", "is_special",
            "is_madishf", "routine_minute", "n_same_time"]


def metar_path(cfg: dict, iata: str):
    return silver_dir(cfg) / "metar" / f"{iata}.parquet"


def flag_and_dedupe(con, raw: pd.DataFrame) -> pd.DataFrame:
    """All raw rows with their flags, `keep` (one True per station and time) and `drop_reason`.
    `raw` columns: station, iem_id, valid (UTC), metar, file_row. Pure (testable)."""
    flagged = run_sql(con, "metar_flags", metar_raw=raw)
    return run_sql(con, "metar_dedupe", metar_flagged=flagged)


def parse_reports(texts: pd.Series) -> pd.DataFrame:
    """parse_metar_features on every text (same index). The 4 yes/no features become nullable
    booleans: missing (NA) when the report could not be parsed (parse_ok False)."""
    parsed = pd.DataFrame([parse_metar_features(t) for t in texts], index=texts.index)
    for col in BOOL_FEATURES:
        parsed[col] = parsed[col].astype("boolean")       # NaN of a failed parse -> NA
    return parsed


def build_station(iata: str, cfg: dict) -> dict:
    """Build one station file and return its log. Top-level function for worker processes."""
    with Timer() as timer:
        raw = load.read_metar(iata, *ALL_TIME, cfg=cfg).reset_index(drop=True)
        raw = pd.DataFrame({"station": iata, "iem_id": raw["station"], "valid": raw["valid"],
                            "metar": raw["metar"], "file_row": range(len(raw))})
        if raw.empty:
            log = {"table": "metar", "station": iata, "rows_in": 0, "rows_out": 0,
                   "note": "no raw METAR file or empty file"}
            write_log(cfg, "metar", iata, log)
            return log
        ranked = flag_and_dedupe(connect(threads=1), raw)
        kept = ranked[ranked["keep"]].reset_index(drop=True)
        out = pd.concat([kept[OUT_COLS], parse_reports(kept["metar"])], axis=1)
        validate(METAR, out, f"metar {iata}")
        write_parquet(out, metar_path(cfg, iata))

    log = {
        "table": "metar", "station": iata, "iem_ids": sorted(raw["iem_id"].dropna().unique()),
        "seconds": timer.seconds, "rows_in": len(raw), "rows_out": len(out),
        "dropped_by_reason": value_counts(ranked.loc[~ranked["keep"], "drop_reason"]),
        "times_with_several_rows": int(kept["n_same_time"].gt(1).sum()),
        "first_valid": out["valid"].min(), "last_valid": out["valid"].max(),
        "routine_minute": int(out["routine_minute"].iloc[0]),
        "special": int(out["is_special"].sum()),
        "cor": int(out["is_cor"].sum()),
        "maintenance": int(out["maintenance"].sum()),
        "madishf_kept_alone": int(out["is_madishf"].sum()),
        "parse_failures": int((~out["parse_ok"]).sum()),
        "thunderstorm_reports": int(out["thunderstorm"].sum()),
    }
    write_log(cfg, "metar", iata, log)
    return log


def print_log(log: dict) -> None:
    if log["rows_in"] == 0:
        print(f"metar {log['station']}: no data")
        return
    print(f"metar {log['station']}: {log['rows_in']:,} rows in -> {log['rows_out']:,} out | "
          f"dropped {log['dropped_by_reason']} | parse failures {log['parse_failures']} | "
          f"{log['first_valid']:%Y-%m-%d} -> {log['last_valid']:%Y-%m-%d} | {log['seconds']} s")
