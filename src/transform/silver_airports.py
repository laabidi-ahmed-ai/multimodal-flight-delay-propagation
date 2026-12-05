"""Silver table silver/airports.parquet: one row per BTS AirportID (sql/silver/airports.sql).

Built from every BTS month on disk, whatever --start / --end say: the table must know every
airport and every code of the whole period (a renamed airport, such as Palm Beach, shows its new
code only in later months), and flights of any month look up their time zone here.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import airportsdata
import pandas as pd

from src.transform import load
from src.transform.schemas import AIRPORTS, validate
from src.transform.silver_io import Timer, connect, run_sql, silver_dir, write_log, write_parquet

AIRPORT_COLS = ["FlightDate", "Origin", "OriginAirportID", "Dest", "DestAirportID"]


def bts_airport_codes(month: str, cfg: dict) -> pd.DataFrame:
    """(airport_id, code, first_date, last_date, n_rows) of one BTS month, origins and
    destinations together. Top-level function so that worker processes can run it."""
    df = load.read_bts_month(month, columns=AIRPORT_COLS, cfg=cfg)
    both = pd.concat([
        df[["FlightDate", "OriginAirportID", "Origin"]].set_axis(["day", "airport_id", "code"],
                                                                 axis=1),
        df[["FlightDate", "DestAirportID", "Dest"]].set_axis(["day", "airport_id", "code"],
                                                             axis=1),
    ])
    return (both.groupby(["airport_id", "code"])["day"]
            .agg(first_date="min", last_date="max", n_rows="size").reset_index())


def airportsdata_table() -> pd.DataFrame:
    """(code, tz) for every IATA code of the airportsdata package."""
    table = airportsdata.load("IATA")
    return pd.DataFrame({"code": list(table), "tz": [row["tz"] for row in table.values()]})


def build_airports(con, codes: pd.DataFrame, ap_data: pd.DataFrame, stations: pd.DataFrame,
                   aliases: dict, hubs: list[str]) -> pd.DataFrame:
    """Run sql/silver/airports.sql on the given tables (pure: no file read, testable)."""
    alias_df = pd.DataFrame({"seen_code": list(aliases), "known_code": list(aliases.values())},
                            dtype="str")
    return run_sql(con, "airports", bts_codes=codes, aliases=alias_df, ap_data=ap_data,
                   stations=stations[["iata", "icao", "lat", "lon"]],
                   hubs=pd.DataFrame({"code": hubs}, dtype="str"))


def run(cfg: dict, workers: int = 4) -> pd.DataFrame:
    """Build, check, validate and write silver/airports.parquet; return the table."""
    with Timer() as timer:
        months = load.bts_months_on_disk(cfg)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(bts_airport_codes, months, [cfg] * len(months)))
        codes = pd.concat(parts, ignore_index=True)
        stations = load.read_stations(cfg)
        airports = build_airports(connect(), codes, airportsdata_table(), stations,
                                  cfg.get("airport_aliases") or {}, cfg["hubs"])
        two_zones = airports[airports["n_known_codes"] > 1]
        if len(two_zones):     # two codes of one AirportID map to two different airports
            raise ValueError(f"AirportIDs with codes of different airports:\n{two_zones}")
        validate(AIRPORTS, airports, "airports")
        write_parquet(airports, silver_dir(cfg) / "airports.parquet")

    unmatched_stations = sorted(set(stations["iata"]) - set(airports["station"].dropna()))
    log = {
        "table": "airports", "months_read": len(months), "seconds": timer.seconds,
        "rows_in": int(codes["n_rows"].sum()),       # airport appearances (origin + dest)
        "rows_out": len(airports),
        "codes": int(airports["codes"].str.split(",").str.len().sum()),
        "airport_ids_with_several_codes": airports.loc[
            airports["codes"].str.contains(","), ["airport_id", "codes"]].to_dict("records"),
        "missing_tz": int(airports["tz"].isna().sum()),
        "with_weather_station": int(airports["has_weather_station"].sum()),
        "hubs": int(airports["is_hub"].sum()),
        "stations_without_bts_airport": unmatched_stations,
    }
    write_log(cfg, "airports", "all", log)
    print(f"airports: {log['rows_in']:,} airport appearances in {len(months)} months -> "
          f"{len(airports)} airports ({log['codes']} codes), missing tz {log['missing_tz']}, "
          f"weather stations {log['with_weather_station']}, {timer.seconds} s")
    return airports
