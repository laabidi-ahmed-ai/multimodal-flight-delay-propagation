"""Gold steps: pure functions, one per SQL file of sql/gold/ (tables in, table out).

Gold = one row per hub departure with every model input known at T_pred (scheduled departure
- 2 h, each source minus its availability margin; each radar frame also checked against the
time its image was written on IEM), the labels and the analysis columns.
No file is read here: src/transform/build_gold.py reads Silver, calls these steps in order and
writes gold/gold_YYYY_MM.parquet. The same steps run on hand-made tables in tests/test_gold.py.

Order of the steps for one month M (flights of M-1, M and M+1 are given, so that previous /
next legs, traffic and the network state are right at the month borders):
  legs -> departures -> chain, traffic, network -> weather targets -> METAR, TAF, radar
  -> calendar, storm days, events -> assemble (gold.sql) -> set_gold_types -> pandera.
"""
from __future__ import annotations

import re
from collections.abc import Callable
from pathlib import Path

import pandas as pd

from src.features.calendar import days_to_holiday, major_holidays
from src.features.rotation import MIN_GROUND_MIN
from src.features.traffic import LATE_MIN, NETWORK_WINDOW_H
from src.ingest.utils import REPO_ROOT
from src.transform.load import CROP_OK
from src.transform.parse_taf import TAF_HORIZON_H
from src.transform.schemas import GOLD_COLUMNS, GOLD_DTYPES, RADAR_PUBLISHED_LATE
from src.transform.silver_io import run_sql
from src.transform.to_utc import UTC_DTYPE

GOLD_SQL_DIR = REPO_ROOT / "sql" / "gold"
METAR_MAX_AGE_H = 24       # a METAR older than this at T_pred describes another day: not used
SIDES = {"o": ("origin_station", "sched_dep_utc"),    # side -> (station, TAF target time)
         "d": ("dest_station", "sched_arr_utc")}
GOLD_VARIANTS = "gold_variants"     # <data_dir>/gold_variants/<name>/: Gold copies for checks


def gold_root(cfg: dict, variant: str | None = None) -> Path:
    """The folder of a Gold table (nothing is created here).

    variant None -> <data_dir>/gold/, the real Gold (always built with config.yaml); a variant name
    -> <data_dir>/gold_variants/<name>/, a copy for a check. build_gold writes here and
    src/models/data.py reads here, so the two never disagree. A variant must be one plain folder
    name (letters, digits, _ and -), so it can never point outside gold_variants/.
    """
    if variant is None:
        return Path(cfg["data_dir"]) / "gold"
    if not re.fullmatch(r"[A-Za-z0-9_-]+", variant):
        raise ValueError(f"Gold variant {variant!r}: use one plain folder name "
                         "(letters, digits, _ and -)")
    return Path(cfg["data_dir"]) / GOLD_VARIANTS / variant


def gold_folder_label(variant: str | None = None) -> str:
    """'gold' or 'gold_variants/<name>': the folder as written in logs and MLflow."""
    return "gold" if variant is None else f"{GOLD_VARIANTS}/{variant}"


def gold_sql(con, name: str, params: dict | None = None, **tables) -> pd.DataFrame:
    """Run sql/gold/<name>.sql on pandas tables (see silver_io.run_sql)."""
    return run_sql(con, name, params, sql_dir=GOLD_SQL_DIR, **tables)


# ---- rotation, traffic, network ----------------------------------------------------------

def build_legs(con, flights: pd.DataFrame, threshold_h: float,
               min_ground_min: float = MIN_GROUND_MIN) -> pd.DataFrame:
    """Previous / next leg, link rules and chains of every flight row (legs.sql).
    `flights` = Silver rows of several months with a row_order column (file order)."""
    return gold_sql(con, "legs", {"threshold_h": threshold_h, "min_ground_min": min_ground_min},
                    flights=flights)


def build_departures(con, month_flights: pd.DataFrame, legs: pd.DataFrame,
                     airports: pd.DataFrame, t_pred_h: float) -> pd.DataFrame:
    """Hub departures of the month with T_pred, stations, previous-leg status and labels."""
    return gold_sql(con, "departures", {"t_pred_h": t_pred_h}, month_flights=month_flights,
                    legs=legs, airports=airports)


def chain_features(con, legs: pd.DataFrame, deps: pd.DataFrame) -> pd.DataFrame:
    return gold_sql(con, "chain", legs=legs, deps=deps[["flight_key", "t_pred"]])


def traffic_features(con, flights: pd.DataFrame, deps: pd.DataFrame) -> pd.DataFrame:
    cols = ["flight_key", "OriginAirportID", "DestAirportID", "sched_dep_utc", "sched_arr_utc"]
    return gold_sql(con, "traffic", flights=flights, deps=deps[cols])


def network_features(con, flights: pd.DataFrame, deps: pd.DataFrame,
                     window_h: float = NETWORK_WINDOW_H,
                     late_min: float = LATE_MIN) -> pd.DataFrame:
    return gold_sql(con, "network", {"window_h": window_h, "late_min": late_min},
                    flights=flights, deps=deps[["flight_key", "OriginAirportID", "t_pred"]])


# ---- weather ------------------------------------------------------------------------------

def weather_targets(deps: pd.DataFrame) -> pd.DataFrame:
    """One row per (flight, side): the station, T_pred and the TAF target time (scheduled
    departure at the origin, scheduled arrival at the destination). side 'o' / 'd'."""
    parts = []
    for side, (station_col, target_col) in SIDES.items():
        parts.append(pd.DataFrame({
            "flight_key": deps["flight_key"], "side": side,
            "station": deps[station_col], "t_pred": deps["t_pred"],
            "target": deps[target_col]}))
    out = pd.concat(parts, ignore_index=True)
    out["station"] = out["station"].astype("str")
    return out


def _with_cutoff(targets: pd.DataFrame, margin_min: float) -> pd.DataFrame:
    """targets + cutoff = T_pred - margin (the newest time a source may have)."""
    return targets.assign(cutoff=targets["t_pred"] - pd.Timedelta(minutes=margin_min))


def metar_features(con, targets: pd.DataFrame, metar: pd.DataFrame, margin_min: float,
                   max_age_h: float = METAR_MAX_AGE_H) -> pd.DataFrame:
    t = _with_cutoff(targets, margin_min)[["flight_key", "side", "station", "t_pred", "cutoff"]]
    return gold_sql(con, "metar", {"max_age_h": max_age_h}, targets=t, metar=metar)


def taf_features(con, targets: pd.DataFrame, products: pd.DataFrame, groups: pd.DataFrame,
                 taf_stations: pd.DataFrame, margin_min: float,
                 horizon_h: float = TAF_HORIZON_H) -> pd.DataFrame:
    t = _with_cutoff(targets, margin_min)
    return gold_sql(con, "taf", {"horizon_h": horizon_h}, targets=t, products=products,
                    groups=groups, taf_stations=taf_stations)


def radar_frames(con, targets: pd.DataFrame, radar: pd.DataFrame, margin_min: float,
                 n_frames: int) -> pd.DataFrame:
    return gold_sql(con, "radar_frames", {"margin_min": margin_min, "n_frames": n_frames},
                    targets=targets[["flight_key", "side", "station", "t_pred"]], radar=radar)


def add_radar_status(frames: pd.DataFrame,
                     status_of: Callable[[str, pd.Timestamp], str]) -> pd.DataFrame:
    """status of every frame (only 'ok' frames are used, radar_summary.sql):
    - crop found in Silver and image written at or before T_pred - margin -> 'ok'
      (also when the publication time is unknown: counted in the Gold log);
    - crop found but image written after T_pred - margin -> 'published after T_pred';
    - crop not found -> the reason given by status_of(station, hour) (in the build:
      load.crop_status), called once per distinct missing (station, hour)."""
    out = frames.copy()
    out["status"] = CROP_OK
    out.loc[out["found"] & out["published_late"], "status"] = RADAR_PUBLISHED_LATE
    missing = out.loc[~out["found"], ["station", "hour_utc"]].drop_duplicates()
    reasons = {(s, h): status_of(s, h) for s, h in zip(missing["station"], missing["hour_utc"],
                                                       strict=True)}
    absent = ~out["found"]
    out.loc[absent, "status"] = [reasons[(s, h)] for s, h in
                                 zip(out.loc[absent, "station"], out.loc[absent, "hour_utc"],
                                     strict=True)]
    return out


def radar_summary(con, frames: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    return gold_sql(con, "radar_summary", {"n_frames": n_frames}, frames=frames)


# ---- calendar, storm days, events -----------------------------------------------------------

def calendar_table(days: pd.Series) -> pd.DataFrame:
    """(day, days_to_holiday) for the given local dates (holidays of the years around)."""
    days = pd.Series(pd.to_datetime(days).unique()).sort_values(ignore_index=True)
    years = range(days.dt.year.min() - 1, days.dt.year.max() + 2) if len(days) else []
    return pd.DataFrame({"day": days.astype("datetime64[us]"),
                         "days_to_holiday": days_to_holiday(days, major_holidays(years))})


def events_table(cfg: dict) -> pd.DataFrame:
    """(first_day, last_day, name) from config event_days (no overlap allowed: one name a day)."""
    rows = [(pd.Timestamp(e["first_day"]), pd.Timestamp(e["last_day"]), e["name"])
            for e in cfg.get("event_days") or []]
    out = pd.DataFrame(rows, columns=["first_day", "last_day", "name"])
    ordered = out.sort_values("first_day")
    if (ordered["first_day"].iloc[1:].to_numpy() <= ordered["last_day"].iloc[:-1].to_numpy()).any():
        raise ValueError("config event_days overlap: a day would get two event names")
    return out.astype({"first_day": "datetime64[us]", "last_day": "datetime64[us]",
                       "name": "str"})


def storm_days(con, metar: pd.DataFrame, airports: pd.DataFrame) -> pd.DataFrame:
    stations = airports.loc[airports["station"].notna(), ["station", "tz"]]
    return gold_sql(con, "storm_days", metar=metar, airports=stations)


# ---- assembly -------------------------------------------------------------------------------

def gold_month(con, month: str, flights: pd.DataFrame, airports: pd.DataFrame, weather: dict,
               radar: pd.DataFrame, cfg: dict, status_of: Callable[[str, pd.Timestamp], str],
               steps: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every Gold step of one month on tables in memory (no file read, no file written).

    flights: Silver rows of M-1, M, M+1 with row_order. weather: {"metar", "products",
    "groups", "taf_stations"}. radar: Silver radar features. status_of(station, hour): reason
    of an absent crop (load.crop_status in the build). steps: filled with seconds per step.
    Returns (Gold rows with their final types, radar frames) - one Gold row per hub departure
    of `month`, checked here (a join that loses or duplicates rows stops the build).
    """
    steps = {} if steps is None else steps
    margins = cfg["availability_margin_minutes"]
    n_frames = cfg["radar"]["frames_before_t_pred"]

    def step(name, fn, *args, **kwargs):
        start = pd.Timestamp.now()
        result = fn(*args, **kwargs)
        steps[name] = round((pd.Timestamp.now() - start).total_seconds(), 2)
        return result

    in_month = flights["FlightDate"].dt.strftime("%Y-%m").eq(month)
    month_flights = flights[in_month & flights["is_hub_departure"]].reset_index(drop=True)
    legs = step("legs", build_legs, con, flights, cfg["chain_break_ground_time_hours"])
    deps = step("departures", build_departures, con, month_flights, legs, airports,
                cfg["t_pred_hours_before_departure"])
    chain = step("chain", chain_features, con, legs, deps)
    traffic = step("traffic", traffic_features, con, flights, deps)
    network = step("network", network_features, con, flights, deps)
    targets = weather_targets(deps)
    metar = step("metar", metar_features, con, targets, weather["metar"], margins["metar"])
    taf = step("taf", taf_features, con, targets, weather["products"], weather["groups"],
               weather["taf_stations"], margins["taf"])
    frames = step("radar_frames", radar_frames, con, targets, radar, margins["radar"], n_frames)
    frames = step("radar_status", add_radar_status, frames, status_of)
    radar_sum = step("radar_summary", radar_summary, con, frames, n_frames)
    hubs = airports[airports["is_hub"]]
    storm = step("storm_days", storm_days, con,
                 weather["metar"][weather["metar"]["station"].isin(hubs["station"])], hubs)
    out = step("assemble", assemble, con, deps=deps, chain=chain, traffic=traffic,
               network=network, metar=metar, taf=taf, radar=radar_sum,
               calendar=calendar_table(month_flights["FlightDate"]), storm=storm,
               events=events_table(cfg))
    if len(out) != len(month_flights) or not out["id_flight_key"].is_unique:
        raise RuntimeError(f"{month}: {len(month_flights)} hub departures in, {len(out)} Gold "
                           "rows out (a join duplicated or lost rows: Golden rule 5)")
    return set_gold_types(out), frames


def input_columns(columns) -> list[str]:
    """The model inputs of a Gold table: the x_ columns, and nothing else (Golden rule 2:
    labels y_, analysis aux_, ids id_ and timestamps ts_ are never inputs)."""
    return [c for c in columns if c.startswith("x_")]


def assemble(con, **tables: pd.DataFrame) -> pd.DataFrame:
    """gold.sql on the pieces: deps, chain, traffic, network, metar, taf, radar, calendar,
    storm, events. One row out per row of deps."""
    return gold_sql(con, "gold", **tables)


def set_gold_types(gold: pd.DataFrame) -> pd.DataFrame:
    """Cast every column to the type of its spec line (schemas.GOLD_COLUMNS), so that every
    month file has the SAME types (DuckDB gives Int64 / boolean only when a NULL is present).
    A non-nullable boolean is NOT filled: a missing value stays and fails the schema."""
    out = gold.copy()
    for name, kind, _rule in GOLD_COLUMNS:
        if name not in out.columns:
            continue                                      # the schema reports it
        if kind == "utc?":
            out[name] = pd.to_datetime(out[name], utc=True).astype(UTC_DTYPE)
        elif kind == "day":
            out[name] = pd.to_datetime(out[name]).astype("datetime64[ns]")
        elif kind in GOLD_DTYPES:
            out[name] = out[name].astype(GOLD_DTYPES[kind])
    return out
