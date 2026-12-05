"""Silver table silver/flights/flights_YYYY_MM.parquet: every BTS row, in UTC, flagged.

Steps for one month:
1. read the BTS month (load.read_bts_month: clock times as TEXT);
2. Python: UTC times and their flags with the TESTED functions of src/transform/to_utc.py
   (time zones keyed by AirportID, from silver/airports.parquet: every airport has one);
3. SQL (sql/silver/flights.sql): tail, flight_key, three-state sched_inconsistent,
   time_quality, hub flag, split, y_ / aux_ prefixes;
4. checks + pandera schema + Parquet + JSON log. No row is ever dropped.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.transform import load
from src.transform.schemas import FLIGHTS, validate
from src.transform.silver_io import (
    Timer,
    connect,
    run_sql,
    silver_dir,
    value_counts,
    write_log,
    write_parquet,
)
from src.transform.to_utc import (
    arrival_check,
    scheduled_arrival_utc,
    time_issue_series,
    to_utc_series,
    usable_duration,
    utc_to_local_series,
)

FLIGHT_COLS = list(dict.fromkeys(
    load.BTS_COLS + ["Distance", "CancellationCode", "TaxiOut", "WheelsOff"]))


def flights_path(cfg: dict, month: str):
    return silver_dir(cfg) / "flights" / f"flights_{month.replace('-', '_')}.parquet"


def number_as_integer(df: pd.DataFrame) -> pd.DataFrame:
    """Flight number as a nullable integer (Int64) in every month.

    One empty flight number would make pandas read the whole month as floats, and the key would
    say '1080.0' instead of '1080'. The row is kept; its number is missing (<NA>).
    """
    out = df.copy()
    out["Flight_Number_Reporting_Airline"] = out["Flight_Number_Reporting_Airline"].astype("Int64")
    return out


def zones_by_airport_id(airports: pd.DataFrame) -> dict[str, str]:
    """{'10397': 'America/New_York', ...}: AirportID AS TEXT -> zone. Text because the to_utc
    functions accept text codes only; the AirportID (not the 3-letter code) is stable when an
    airport is renamed (PBI -> DJT keeps 14027)."""
    known = airports.dropna(subset=["tz"])
    return dict(zip(known["airport_id"].astype(str), known["tz"], strict=True))


def add_utc_columns(df: pd.DataFrame, tz_by_id: dict[str, str]) -> pd.DataFrame:
    """Scheduled UTC departure / arrival and their flags (pure function, same rows out).

    dep_time_issue: 'ok' or why sched_dep_utc is missing (invalid / no_time_zone / dst_...).
    duration_issue: 'ok' or 'invalid_duration' (CRSElapsedTime missing, zero or negative).
    arr_day_shift / arr_diff_min: computed arrival vs CRSArrTime, turned into the three-state
    sched_inconsistent by flights.sql.
    """
    out = df.copy()
    origin, dest = df["OriginAirportID"].astype(str), df["DestAirportID"].astype(str)
    dep = to_utc_series(df["FlightDate"], df["CRSDepTime"], origin, tz_by_id)
    issue = time_issue_series(df["FlightDate"], df["CRSDepTime"], origin, dep, tz_by_id)
    out["sched_dep_utc"] = dep
    out["dep_time_issue"] = issue.replace("", "ok")          # '' = no problem -> 'ok'
    out["sched_arr_utc"] = scheduled_arrival_utc(dep, df["CRSElapsedTime"])
    out["duration_issue"] = np.where(usable_duration(df["CRSElapsedTime"]), "ok",
                                     "invalid_duration")
    arr_local = utc_to_local_series(out["sched_arr_utc"], dest, tz_by_id)
    check = arrival_check(df["FlightDate"], df["CRSArrTime"], arr_local)
    out["arr_day_shift"] = check["day_shift"]
    out["arr_diff_min"] = check["diff_min"]
    return out


def splits_table(cfg: dict) -> pd.DataFrame:
    """(split, first_day, last_day) from config split (both days included)."""
    rows = [(name, pd.Timestamp(days[0]), pd.Timestamp(days[1]))
            for name, days in cfg["split"].items()]
    return pd.DataFrame(rows, columns=["split", "first_day", "last_day"])


def finalize(con, bts_utc: pd.DataFrame, airports: pd.DataFrame,
             splits: pd.DataFrame) -> pd.DataFrame:
    """Run sql/silver/flights.sql (pure: testable on hand-made rows)."""
    return run_sql(con, "flights", bts=bts_utc, airports=airports[["airport_id", "is_hub"]],
                   splits=splits)


def month_checks(raw: pd.DataFrame, out: pd.DataFrame) -> dict:
    """Numbers for the month's log."""
    flown = out["Cancelled"].eq(0) & out["Diverted"].eq(0)
    has_delay = out["y_DepDelay"].notna()
    old_key = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin"]
    hub_flown = out["is_hub_departure"] & out["Cancelled"].eq(0)
    bad_tail = out["tail"].isna()
    lower_case_tail = out["tail_raw"].fillna("").str.contains("[a-z]", regex=True)
    return {
        "rows_in": len(raw), "rows_out": len(out),
        "missing_sched_dep_utc": int(out["sched_dep_utc"].isna().sum()),
        "missing_sched_arr_utc": int(out["sched_arr_utc"].isna().sum()),
        "dep_time_issue": value_counts(out["dep_time_issue"]),
        "duration_issue": value_counts(out["duration_issue"]),
        "sched_inconsistent": value_counts(out["sched_inconsistent"]),
        "sched_inconsistent_by_airline": value_counts(
            out.loc[out["sched_inconsistent"].eq("inconsistent"), "Reporting_Airline"]),
        "time_quality": value_counts(out["time_quality"]),
        "flight_key_unique": bool(out["flight_key"].is_unique),
        "old_key_duplicate_rows": int(out.duplicated(old_key, keep=False).sum()),
        "flight_number_missing": out.loc[out["Flight_Number_Reporting_Airline"].isna(),
                                         "flight_key"].tolist(),
        "tail_missing": int(bad_tail.sum()),
        "tail_missing_flown": int((bad_tail & ~out["Cancelled"].eq(1)).sum()),
        "tail_with_lower_case": out.loc[lower_case_tail, ["flight_key", "tail_raw", "tail"]]
                                   .to_dict("records"),
        "cancelled": int(out["Cancelled"].eq(1).sum()),
        "diverted": int(out["Diverted"].eq(1).sum()),
        "flown_without_DepDelay": int((flown & ~has_delay).sum()),
        "DepDel15_disagrees_with_DepDelay": int(
            (has_delay & (out["y_DepDel15"] != (out["y_DepDelay"] >= 15).astype(float))).sum()),
        "hub_departures": int(out["is_hub_departure"].sum()),
        "hub_departures_not_cancelled_by_split": value_counts(out.loc[hub_flown, "split"]),
        "split": value_counts(out["split"]),
    }


def build_month(month: str, cfg: dict, airports: pd.DataFrame) -> dict:
    """Build, check, validate and write one month; return its log. Top-level function so that
    worker processes can run it."""
    with Timer() as timer:
        raw = load.read_bts_month(month, columns=FLIGHT_COLS, cfg=cfg)
        raw["src_row"] = np.arange(len(raw))
        raw = number_as_integer(raw)
        bts_utc = add_utc_columns(raw, zones_by_airport_id(airports))
        out = finalize(connect(threads=2), bts_utc, airports, splits_table(cfg))
        if len(out) != len(raw):          # Golden rule 5: never lose a row silently
            raise RuntimeError(f"{month}: {len(raw)} rows in, {len(out)} rows out")
        validate(FLIGHTS, out, f"flights {month}")
        write_parquet(out, flights_path(cfg, month))
    log = {"table": "flights", "month": month, "seconds": timer.seconds,
           **month_checks(raw, out)}
    write_log(cfg, "flights", month.replace("-", "_"), log)
    return log


def print_log(log: dict) -> None:
    print(f"flights {log['month']}: {log['rows_in']:,} rows in -> {log['rows_out']:,} out | "
          f"no UTC dep {log['missing_sched_dep_utc']} | sched_inconsistent "
          f"{log['sched_inconsistent'].get('inconsistent', 0)} | key unique "
          f"{log['flight_key_unique']} | {log['seconds']} s")
