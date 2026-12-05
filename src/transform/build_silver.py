"""Build the Silver layer: raw files (Bronze) -> clean, UTC, deduplicated, parsed Parquet files.

Usage (from the repo root, inside the venv):
    python -m src.transform.build_silver --tables airports,flights,metar,taf,radar
        --start 2025-07 --end 2025-07 --stations ATL,JFK,MIA      (a small sample first)
    python -m src.transform.build_silver                           (everything)

--start / --end (YYYY-MM) choose the months of flights and radar (default: every month on
disk); --stations (stations.csv codes) chooses the METAR / TAF stations, built over the whole
period (default: all). airports is always built from every BTS month.
Finished parts are skipped (resumable) unless --force. Outputs: <data_dir>/silver/, logs in
<data_dir>/silver/_logs/. Nothing is written inside the repo.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from src.ingest.utils import load_config
from src.transform import (
    load,
    silver_airports,
    silver_flights,
    silver_metar,
    silver_radar,
    silver_taf,
)
from src.transform.silver_io import Timer, months_between, silver_dir, write_log

TABLES = ["airports", "flights", "metar", "taf", "radar"]
FLIGHT_WORKERS_MAX = 6     # one BTS month in memory per worker: ~1-2 GB each
RADAR_WORKERS_MAX = 10     # no measured gain above about 8 processes


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the Silver tables under <data_dir>/silver.")
    p.add_argument("--tables", default=",".join(TABLES),
                   help=f"comma-separated, among {','.join(TABLES)} (default: all)")
    p.add_argument("--start", help="first month YYYY-MM for flights / radar (default: first)")
    p.add_argument("--end", help="last month YYYY-MM for flights / radar (default: last)")
    p.add_argument("--stations", help="comma-separated stations.csv codes for metar / taf")
    p.add_argument("--force", action="store_true", help="rebuild parts that already exist")
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                   help="worker processes (default: CPU count - 2)")
    args = p.parse_args(argv)
    args.tables = [t.strip() for t in args.tables.split(",") if t.strip()]
    unknown = sorted(set(args.tables) - set(TABLES))
    if unknown:
        p.error(f"unknown table(s): {unknown}")
    return args


def choose_months(on_disk: list[str], start: str | None, end: str | None) -> list[str]:
    """The months on disk inside [start, end] (either bound may be missing)."""
    if not on_disk:
        return []
    wanted = set(months_between(start or on_disk[0], end or on_disk[-1]))
    return [m for m in on_disk if m in wanted]


def choose_stations(stations: pd.DataFrame, wanted: str | None) -> pd.DataFrame:
    """Rows of stations.csv for the --stations codes (all rows if not given)."""
    if not wanted:
        return stations
    codes = [c.strip().upper() for c in wanted.split(",") if c.strip()]
    unknown = sorted(set(codes) - set(stations["iata"]))
    if unknown:
        raise SystemExit(f"--stations: not in stations.csv: {unknown}")
    return stations[stations["iata"].isin(codes)]


def run_flights(cfg: dict, months: list[str], force: bool, workers: int) -> list[dict]:
    """Every month of `months` (skip finished ones unless force), in worker processes."""
    airports = pd.read_parquet(silver_dir(cfg) / "airports.parquet")
    todo = [m for m in months if force or not silver_flights.flights_path(cfg, m).exists()]
    for m in sorted(set(months) - set(todo)):
        print(f"flights {m}: file exists, skipped (use --force to rebuild)")
    logs = []
    with ProcessPoolExecutor(max_workers=min(workers, FLIGHT_WORKERS_MAX)) as pool:
        for log in pool.map(silver_flights.build_month, todo, [cfg] * len(todo),
                            [airports] * len(todo)):
            silver_flights.print_log(log)
            logs.append(log)
    return logs


def run_metar(cfg: dict, stations: pd.DataFrame, force: bool, workers: int) -> list[dict]:
    codes = [c for c in stations["iata"]
             if force or not silver_metar.metar_path(cfg, c).exists()]
    for c in sorted(set(stations["iata"]) - set(codes)):
        print(f"metar {c}: file exists, skipped")
    logs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for log in pool.map(silver_metar.build_station, codes, [cfg] * len(codes)):
            silver_metar.print_log(log)
            logs.append(log)
    return logs


def run_taf(cfg: dict, stations: pd.DataFrame, force: bool, workers: int) -> list[dict]:
    todo = stations[[force or not all(p.exists() for p in silver_taf.part_paths(cfg, c))
                     for c in stations["iata"]]]
    for c in sorted(set(stations["iata"]) - set(todo["iata"])):
        print(f"taf {c}: parts exist, skipped")
    logs = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for log in pool.map(silver_taf.build_station, todo["iata"], todo["icao"],
                            [cfg] * len(todo)):
            silver_taf.print_log(log)
            logs.append(log)
    logs.append(silver_taf.combine_parts(cfg))
    return logs


def total(logs: list[dict], key: str) -> int:
    return int(sum(log.get(key, 0) or 0 for log in logs))


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    stations = choose_stations(load.read_stations(cfg), args.stations)
    summary = {"args": {k: v for k, v in vars(args).items()}, "tables": {}}

    def record(table: str, timer: Timer, logs: list[dict]) -> None:
        summary["tables"][table] = {"seconds": timer.seconds, "parts": len(logs),
                                    "rows_in": total(logs, "rows_in"),
                                    "rows_out": total(logs, "rows_out")}
        print(f"== {table}: {len(logs)} part(s), {summary['tables'][table]['rows_in']:,} rows in"
              f" -> {summary['tables'][table]['rows_out']:,} out, {timer.seconds} s\n")

    airports_file = silver_dir(cfg) / "airports.parquet"
    if "airports" in args.tables or ("flights" in args.tables and not airports_file.exists()):
        with Timer() as t:
            airports = silver_airports.run(cfg, workers=min(args.workers, 8))
        record("airports", t, [{"rows_in": len(airports), "rows_out": len(airports)}])
    if "flights" in args.tables:
        with Timer() as t:
            months = choose_months(load.bts_months_on_disk(cfg), args.start, args.end)
            logs = run_flights(cfg, months, args.force, args.workers)
        record("flights", t, logs)
    if "metar" in args.tables:
        with Timer() as t:
            logs = run_metar(cfg, stations, args.force, args.workers)
        record("metar", t, logs)
    if "taf" in args.tables:
        with Timer() as t:
            logs = run_taf(cfg, stations, args.force, args.workers)
        record("taf", t, logs[:-1])             # the last log is the combined one
    if "radar" in args.tables:
        with Timer() as t:
            months = choose_months(load.radar_months_on_disk(cfg), args.start, args.end)
            logs = silver_radar.run(cfg, months, args.force, min(args.workers, RADAR_WORKERS_MAX))
        record("radar", t, logs)
    stamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
    write_log(cfg, "run", stamp, summary)


if __name__ == "__main__":
    main()
