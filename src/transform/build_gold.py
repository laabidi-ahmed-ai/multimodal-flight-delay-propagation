"""Build the Gold table: one row per hub departure, every input known at T_pred.

Usage (from the repo root, inside the venv):
    python -m src.transform.build_gold --start 2025-07 --end 2025-07     (one month first)
    python -m src.transform.build_gold                                    (every month)

Reads only Silver (radar crops on disk only to explain an absent crop) and writes
<data_dir>/gold/gold_YYYY_MM.parquet plus a JSON log per month in <data_dir>/gold/_logs/.
Month M also reads the Silver flights of M-1 and M+1 (previous / next legs, traffic and network
state across month borders). Finished months are skipped unless --force; rebuild with --force
after changing the availability margins or the radar publication times.

A Gold copy with another chain threshold, for a check (the real Gold stays untouched):
    python -m src.transform.build_gold --chain-hours 24 --gold-dir chain_24h --force --workers 3
The copy goes to <data_dir>/gold_variants/<NAME>/. A threshold other than config.yaml's is
refused for the real Gold, and every log records the threshold it was built with.
"""
from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.ingest.utils import load_config
from src.transform import gold, load
from src.transform.schemas import RADAR_PUBLISHED_LATE, gold_schema, validate
from src.transform.silver_io import (
    Timer,
    _jsonable,
    connect,
    months_between,
    silver_dir,
    value_counts,
    write_parquet,
)

ROW_ORDER_STEP = 10**8      # row_order = month position * 10^8 + BTS file row (file order)
WEATHER_DAYS_BEFORE = 3     # weather read from 3 days before the month (T_pred of the 1st, age)
WEATHER_DAYS_AFTER = 2      # ... to 2 days after (UTC departures of the last local day)
GOLD_WORKERS_MAX = 3        # one month needs ~3 months of flights in memory (~2-3 GB)


CHAIN_KEY = "chain_break_ground_time_hours"


def gold_dir(cfg: dict, variant: str | None = None) -> Path:
    """<data_dir>/gold/ or <data_dir>/gold_variants/<variant>/ (gold.gold_root), created."""
    path = gold.gold_root(cfg, variant)
    path.mkdir(parents=True, exist_ok=True)
    return path


def gold_path(cfg: dict, month: str, variant: str | None = None) -> Path:
    return gold_dir(cfg, variant) / f"gold_{month.replace('-', '_')}.parquet"


def gold_log_path(cfg: dict, month: str, variant: str | None = None) -> Path:
    return gold_dir(cfg, variant) / "_logs" / f"gold_{month.replace('-', '_')}.json"


def write_gold_log(cfg: dict, month: str, info: dict, variant: str | None = None) -> Path:
    """<gold folder>/_logs/gold_YYYY_MM.json (same JSON format as the Silver logs)."""
    path = gold_log_path(cfg, month, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=_jsonable), encoding="utf-8")
    return path


def build_config(cfg: dict, chain_hours: float | None = None,
                 variant: str | None = None) -> dict:
    """The config of this build: config.yaml, with chain_break_ground_time_hours replaced by
    --chain-hours when given. Refused (ValueError) when that threshold differs from
    config.yaml's and the build would write into the REAL Gold folder (no --gold-dir): the
    real Gold must always match the config, which every Phase 2 run reads."""
    if chain_hours is None or chain_hours == cfg[CHAIN_KEY]:
        return cfg
    if variant is None:
        raise ValueError(
            f"--chain-hours {chain_hours:g} differs from config.yaml {CHAIN_KEY} = "
            f"{cfg[CHAIN_KEY]:g}: refused for the real Gold folder ({gold.gold_root(cfg)}). "
            "Write the copy elsewhere with --gold-dir NAME (-> data_dir/gold_variants/NAME/).")
    hours = int(chain_hours) if float(chain_hours).is_integer() else float(chain_hours)
    return {**cfg, CHAIN_KEY: hours}


def check_existing_threshold(cfg: dict, month: str, variant: str | None = None) -> None:
    """A month kept on disk (no --force) must have the chain threshold of this build.

    One Gold folder never mixes two thresholds. Logs without the threshold key are not checked.
    """
    path = gold_log_path(cfg, month, variant)
    if not path.exists():
        return
    built = json.loads(path.read_text(encoding="utf-8")).get(CHAIN_KEY)
    if built is not None and built != cfg[CHAIN_KEY]:
        raise ValueError(f"gold {month} in {gold.gold_folder_label(variant)} was built with a "
                         f"chain threshold of {built} h, this build uses {cfg[CHAIN_KEY]} h: "
                         "rebuild it with --force (one folder, one threshold)")


def silver_flight_months(cfg: dict) -> list[str]:
    files = sorted((silver_dir(cfg) / "flights").glob("flights_????_??.parquet"))
    return [f"{p.stem[8:12]}-{p.stem[13:15]}" for p in files]


def neighbour_months(month: str) -> list[str]:
    """['2025-06', '2025-07', '2025-08'] for '2025-07'."""
    p = pd.Period(month, freq="M")
    return [str(p - 1), str(p), str(p + 1)]


def _ts(value: pd.Timestamp) -> str:
    """A UTC timestamp written as a DuckDB literal."""
    return f"TIMESTAMPTZ '{value:%Y-%m-%d %H:%M:%S}+00'"


# ---- reading Silver -------------------------------------------------------------------------

def read_flights(cfg: dict, months: list[str]) -> pd.DataFrame:
    """Silver flights of the months that exist, in file order (row_order)."""
    parts = []
    for i, m in enumerate(months):
        path = silver_dir(cfg) / "flights" / f"flights_{m.replace('-', '_')}.parquet"
        if path.exists():
            df = pd.read_parquet(path)
            df["row_order"] = i * ROW_ORDER_STEP + df["src_row"]
            parts.append(df)
    return pd.concat(parts, ignore_index=True)


def read_weather(con, cfg: dict, start: pd.Timestamp, end: pd.Timestamp) -> dict:
    """Silver METAR rows, TAF products / groups and the TAF station list for start <= time < end."""
    s = silver_dir(cfg).as_posix()
    window = f"BETWEEN {_ts(start)} AND {_ts(end)}"
    metar = con.execute(
        f"SELECT station, valid, metar, parse_ok, wind_kt, gust_kt, vis_sm, ceiling_ft, "
        f"ts_in_weather, ts_in_remarks, precip, is_special, maintenance "
        f"FROM read_parquet('{s}/metar/*.parquet') WHERE valid {window} "
        f"ORDER BY station, valid").df()
    products = con.execute(
        f"SELECT station, issued, product_id, kind FROM '{s}/taf/taf_products.parquet' "
        f"WHERE issued {window} ORDER BY station, issued").df()
    groups = con.execute(
        f"SELECT station, product_id, issued, is_base, g_from, g_until, beyond_horizon, "
        f"period_bad, wind_kt, gust_kt, vis_sm, ceiling_ft, ts, precip, prob "
        f"FROM '{s}/taf/taf_groups.parquet' WHERE issued {window}").df()
    taf_stations = con.execute(
        f"SELECT DISTINCT station FROM '{s}/taf/taf_products.parquet'").df()
    return {"metar": metar, "products": products, "groups": groups,
            "taf_stations": taf_stations}


def read_radar(cfg: dict, months: list[str]) -> pd.DataFrame:
    cols = ["crop_key", "airport", "hour_utc", "share_ge20", "share_ge40", "max_dbz_near",
            "published_utc"]
    parts = [pd.read_parquet(p, columns=cols) for m in months
             if (p := silver_dir(cfg) / "radar" / f"radar_features_{m.replace('-', '_')}.parquet")
             .exists()]
    return pd.concat(parts, ignore_index=True)


# ---- one month -------------------------------------------------------------------------------

def build_month(month: str, cfg: dict, variant: str | None = None) -> dict:
    """Build, check, validate and write one Gold month into the real Gold folder (variant None)
    or a copy (gold_variants/<variant>/); return its log. `cfg` = the config of this build
    (build_config: the chain threshold may be overridden). Top-level function so that worker
    processes can run it."""
    margins = cfg["availability_margin_minutes"]
    chain_hours = cfg[CHAIN_KEY]
    steps: dict[str, float] = {}
    con = connect(threads=4)
    with Timer() as total:
        with Timer() as t:
            flights = read_flights(cfg, neighbour_months(month))
            airports = pd.read_parquet(silver_dir(cfg) / "airports.parquet")
            month_start = pd.Timestamp(f"{month}-01", tz="UTC")
            weather = read_weather(con, cfg,
                                   month_start - pd.Timedelta(days=WEATHER_DAYS_BEFORE),
                                   month_start + pd.offsets.MonthBegin(1)
                                   + pd.Timedelta(days=WEATHER_DAYS_AFTER))
            radar = read_radar(cfg, neighbour_months(month))
        steps["read_silver"] = t.seconds
        out, frames = gold.gold_month(con, month, flights, airports, weather, radar, cfg,
                                      lambda station, hour: load.crop_status(station, hour, cfg),
                                      steps)
        with Timer() as t:
            validate(gold_schema(margins, chain_hours), out, f"gold {month}")
        steps["validate"] = t.seconds
        write_parquet(out, gold_path(cfg, month, variant))

    log = {"table": "gold", "month": month, "seconds": total.seconds, "step_seconds": steps,
           "margins": margins, CHAIN_KEY: chain_hours,
           "gold_dir": gold.gold_folder_label(variant), "rows_in": len(out), "rows_out": len(out),
           "hub_departures_in_silver": int((flights["FlightDate"].dt.strftime("%Y-%m").eq(month)
                                            & flights["is_hub_departure"]).sum()),
           **month_checks(out, frames)}
    write_gold_log(cfg, month, log, variant)
    return log


# ---- the numbers of the log --------------------------------------------------------------------

def _share(mask: pd.Series) -> float:
    return round(100 * float(mask.mean()), 2) if len(mask) else float("nan")


def _quantiles(s: pd.Series, qs=(0.1, 0.5, 0.9)) -> dict:
    s = s.dropna()
    return {f"p{int(q * 100)}": round(float(s.quantile(q)), 2) for q in qs} if len(s) else {}


def radar_publication_checks(flown: pd.DataFrame, frames: pd.DataFrame) -> dict:
    """Radar publication check of the flown flights: frames 'published after T_pred' (not used)
    and used frames whose publication time is unknown (expected 0)."""
    status = {f"{s}{lag}": flown[f"aux_{s}_radar_status_lag{lag}"].eq(RADAR_PUBLISHED_LATE)
              for s in "od" for lag in range(3)}
    late_any = {s: status[f"{s}0"] | status[f"{s}1"] | status[f"{s}2"] for s in "od"}
    used = frames[frames["status"].eq("ok") & frames["flight_key"].isin(flown["id_flight_key"])]
    no_time = used[used["published_utc"].isna()]
    return {
        "radar_published_late_flights": int((late_any["o"] | late_any["d"]).sum()),
        "radar_published_late_newest_flights": int((status["o0"] | status["d0"]).sum()),
        **{f"{s}_radar_published_late_any": int(late_any[s].sum()) for s in "od"},
        **{f"{s}_radar_published_late_newest": int(status[f"{s}0"].sum()) for s in "od"},
        "radar_used_frames_without_published": len(no_time),
        "radar_used_crops_without_published": int(no_time["crop_key"].nunique()),
    }


def month_checks(out: pd.DataFrame, frames: pd.DataFrame | None = None) -> dict:
    """Counts and match rates of one month (the data-quality report reads them). frames =
    the radar frames of gold_month (for the publication check)."""
    flown = out[out["aux_cancelled"].eq(0) & out["aux_diverted"].eq(0)]
    full_valid = flown["aux_prev_link_valid_full"]
    next_ok_before_div = ~flown["aux_next_label_issue"].isin(
        ["no_next_leg", "next_link_broken", "next_cancelled"]).fillna(False)
    log = {
        "split": value_counts(out["id_split"]),
        "flown": len(flown),
        "label_ok": int(out["label_ok"].sum()),
        "label_issue": value_counts(out["aux_label_issue"]),
        "time_quality": value_counts(out["aux_time_quality"]),
        # --- previous leg (reference numbers use ALL link rules = link_rules) ---
        "prev_link_valid_full_pct": _share(full_valid),
        "prev_status_full_pct": {k: round(100 * v / len(flown), 2) for k, v in
                                 value_counts(flown["aux_prev_status_full"]).items()},
        "prev_has_prev_inputs_pct": _share(flown["x_has_prev"]),
        "prev_status_inputs_pct": {k: round(100 * v / len(flown), 2) for k, v in
                                   value_counts(flown["x_prev_status"]).items()},
        "prev_break_reason_full": value_counts(flown["aux_prev_break_reason_full"]),
        # why the inputs have no previous leg (schedule rules; the reason itself is aux_ only)
        "prev_break_reason_sched": value_counts(flown["aux_prev_break_reason_sched"]),
        "prev_valid_for_inputs_but_broken_full": value_counts(
            flown.loc[flown["x_has_prev"] & ~full_valid, "aux_prev_break_reason_full"]),
        "buffer_min_on_valid_links": _quantiles(flown.loc[full_valid, "x_buffer_min"]),
        # --- next leg (propagation label) ---
        "next_valid_flown_before_diverted_pct": _share(next_ok_before_div),
        "next_label_ok_pct_of_flown": _share(flown["next_label_ok"]),
        "next_label_issue": value_counts(out["aux_next_label_issue"]),
        "chain_leg_number": _quantiles(flown["x_chain_leg_number"], (0.5, 0.9, 0.99)),
        "network_late_share": _quantiles(flown["x_net_late_share"], (0.5, 0.9)),
        "network_no_flight_in_window": int(flown["x_net_n_flights"].eq(0).sum()),
    }
    for side in "od":
        log[f"{side}_metar_status"] = value_counts(flown[f"aux_{side}_metar_status"])
        log[f"{side}_metar_age_min"] = _quantiles(flown[f"x_{side}_metar_age_min"],
                                                  (0.5, 0.95, 1.0))
        skipped = flown[f"aux_{side}_metar_skipped_failed"]
        log[f"{side}_metar_skipped_failed"] = int(skipped.sum())
        log[f"{side}_metar_extra_age_min"] = _quantiles(
            flown.loc[skipped, f"aux_{side}_metar_extra_age_min"], (0.5, 1.0))
        log[f"{side}_metar_backfill"] = int(flown[f"aux_{side}_metar_backfill"].sum())
        log[f"{side}_metar_skipped_fibi"] = int(flown[f"aux_{side}_metar_skipped_fibi"].sum())
        log[f"{side}_taf_status"] = value_counts(flown[f"aux_{side}_taf_status"])
        log[f"{side}_taf_age_h"] = _quantiles(flown[f"x_{side}_taf_age_h"], (0.5, 0.95, 1.0))
        log[f"{side}_taf_kind"] = value_counts(flown[f"x_{side}_taf_kind"])
        for lag in range(3):
            log[f"{side}_radar_status_lag{lag}"] = value_counts(
                flown[f"aux_{side}_radar_status_lag{lag}"])
        n = flown[f"x_{side}_radar_n_frames"]
        log[f"{side}_radar_n_frames"] = value_counts(n.astype("str"))
        log[f"{side}_radar_newest_missing"] = int(
            flown[f"aux_{side}_radar_status_lag0"].ne("ok").sum())
        log[f"{side}_radar_some_missing"] = int(n.lt(3).sum())
        log[f"{side}_radar_all_missing"] = int(n.eq(0).sum())
    if frames is not None:
        log.update(radar_publication_checks(flown, frames))
    log["origin_storm_days"] = int(out.groupby(["id_origin", "id_date"])["aux_origin_storm_day"]
                                   .first().sum())
    log["event_day_rows"] = value_counts(out["aux_event_day"].dropna())
    return log


def print_log(log: dict) -> None:
    print(f"gold {log['month']}: {log['rows_in']:,} hub departures -> {log['rows_out']:,} rows "
          f"| label_ok {log['label_ok']:,} | prev valid (all rules) "
          f"{log['prev_link_valid_full_pct']} % | next ok {log['next_label_ok_pct_of_flown']} %"
          f" | {log['seconds']} s", flush=True)


# ---- command line -------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build <data_dir>/gold/gold_YYYY_MM.parquet.")
    p.add_argument("--start", help="first month YYYY-MM (default: first Silver month)")
    p.add_argument("--end", help="last month YYYY-MM (default: last Silver month)")
    p.add_argument("--force", action="store_true", help="rebuild months that already exist")
    p.add_argument("--workers", type=int, default=1,
                   help=f"months built in parallel (max {GOLD_WORKERS_MAX}; memory)")
    p.add_argument("--chain-hours", type=float,
                   help=f"chain threshold (hours) for this build only (default: config "
                        f"{CHAIN_KEY}); a value other than the config needs --gold-dir")
    p.add_argument("--gold-dir", metavar="NAME",
                   help="write to <data_dir>/gold_variants/NAME/ instead of <data_dir>/gold/")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    variant = args.gold_dir
    # the safety rule first, before anything is read or written
    cfg = build_config(load_config(), args.chain_hours, variant)
    folder = gold.gold_root(cfg, variant)
    on_disk = silver_flight_months(cfg)
    wanted = set(months_between(args.start or on_disk[0], args.end or on_disk[-1]))
    months = [m for m in on_disk if m in wanted]
    todo = [m for m in months if args.force or not gold_path(cfg, m, variant).exists()]
    for m in sorted(set(months) - set(todo)):
        check_existing_threshold(cfg, m, variant)
        print(f"gold {m}: file exists, skipped (use --force to rebuild)")
    print(f"Gold folder: {folder} | chain threshold {cfg[CHAIN_KEY]} h | margins (minutes): "
          f"{cfg['availability_margin_minutes']}", flush=True)
    workers = max(1, min(args.workers, GOLD_WORKERS_MAX))
    if workers == 1:
        for m in todo:
            print_log(build_month(m, cfg, variant))
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for log in pool.map(build_month, todo, [cfg] * len(todo), [variant] * len(todo)):
                print_log(log)


if __name__ == "__main__":
    main()
