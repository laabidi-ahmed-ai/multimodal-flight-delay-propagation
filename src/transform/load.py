"""Loaders: the ONLY functions of src/transform and src/features that read files.

Every path comes from config.yaml (data_dir) through src.ingest.utils.load_config. Nothing is
written. Each loader takes an optional `cfg` (the config dict); without it, config.yaml is read
once and kept in memory.

Airport codes -> ICAO / lat / lon / time zone come from raw/stations.csv only (built by
build_station_list from airportsdata), with config airport_aliases applied (DJT -> PBI).
An ICAO code is never built by prefixing "K".
"""
from __future__ import annotations

import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from src.ingest.utils import load_config
from src.transform.crop_radar import crop_key
from src.transform.to_utc import as_utc

# HHMM local clock text: read as TEXT, never as numbers ("0659" must not become 659)
BTS_TIME_COLS = ["CRSDepTime", "DepTime", "CRSArrTime", "ArrTime", "WheelsOff", "WheelsOn"]
BTS_COLS = [                                   # the default columns of read_bts_month
    "FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Tail_Number",
    "Origin", "Dest", "OriginAirportID", "DestAirportID",
    "CRSDepTime", "DepTime", "CRSArrTime", "ArrTime", "CRSElapsedTime",
    "DepDelay", "DepDel15", "ArrDelay", "ArrDel15", "Cancelled", "Diverted",
    "CarrierDelay", "WeatherDelay", "NASDelay", "SecurityDelay", "LateAircraftDelay",
]
METAR_COLS = ["station", "valid", "metar"]
TAF_COLS = ["station", "valid", "fx_valid", "fx_valid_end", "raw", "ftype",
            "product_id", "is_amendment"]
TAF_TIME_COLS = ["valid", "fx_valid", "fx_valid_end"]

# Reasons returned by load_crop / crop_status (one per absent crop: nothing is silent).
CROP_OK = "ok"
CROP_OUTSIDE = "airport outside radar"        # listed in skipped_airports.txt
CROP_MISSING_IMAGE = "image missing on server"   # listed in missing_files.txt (404 on IEM)
CROP_NOT_IN_FILE = "not in file"              # not downloaded (e.g. an hour no flight needed)


@lru_cache(maxsize=1)
def _default_config() -> dict:
    return load_config()


def _cfg(cfg: dict | None) -> dict:
    return cfg if cfg is not None else _default_config()


def _raw(cfg: dict | None) -> Path:
    return Path(_cfg(cfg)["data_dir"]) / "raw"


def read_bts_month(month: str, columns: list[str] | None = None,
                   cfg: dict | None = None) -> pd.DataFrame:
    """One BTS month ('2025-07') from raw/bts/bts_YYYY_MM.zip: the CSV member (not the readme),
    clock-time columns as TEXT ('0659' must not become 659), FlightDate parsed explicitly."""
    path = _raw(cfg) / "bts" / f"bts_{month.replace('-', '_')}.zip"
    columns = columns or BTS_COLS
    with zipfile.ZipFile(path) as zf:
        csv_name = next(n for n in zf.namelist() if n.lower().endswith(".csv"))
        with zf.open(csv_name) as f:
            df = pd.read_csv(f, usecols=columns, low_memory=False,
                             dtype={c: str for c in BTS_TIME_COLS if c in columns})
    df["FlightDate"] = pd.to_datetime(df["FlightDate"], format="%Y-%m-%d")
    return df


def bts_months_on_disk(cfg: dict | None = None) -> list[str]:
    """Months with a BTS file on disk, oldest first: ['2024-01', ..., '2026-08']."""
    files = sorted((_raw(cfg) / "bts").glob("bts_????_??.zip"))
    return [f"{p.stem[4:8]}-{p.stem[9:11]}" for p in files]


def radar_day_files(month: str, cfg: dict | None = None) -> list[Path]:
    """The daily radar .npz files of one month ('2025-07'), oldest first (empty if none)."""
    year, mm = month.split("-")
    return sorted((_raw(cfg) / "radar_crops" / year / mm).glob("????????.npz"))


def radar_months_on_disk(cfg: dict | None = None) -> list[str]:
    """Months with at least one daily radar .npz file, oldest first."""
    folder = _raw(cfg) / "radar_crops"
    months = {f"{p.parent.parent.name}-{p.parent.name}" for p in folder.glob("????/??/*.npz")}
    return sorted(months)


def read_crop_day(path: Path) -> dict[str, np.ndarray]:
    """Every crop of one daily .npz file: {key 'ATL_2025071520': 384 x 384 uint8 array}."""
    with np.load(path) as z:
        return {key: z[key] for key in z.files}


def read_stations(cfg: dict | None = None) -> pd.DataFrame:
    """raw/stations.csv: iata, icao, lat, lon, tz, is_hub (one row per airport)."""
    return pd.read_csv(_raw(cfg) / "stations.csv")


def airport_lookup(stations: pd.DataFrame, aliases: dict | None = None) -> dict[str, dict]:
    """{code: {"iata", "icao", "lat", "lon", "tz", "is_hub"}} for every stations.csv airport,
    plus one entry per alias (config airport_aliases, e.g. DJT -> the PBI entry), so a code
    seen in BTS finds its station whatever the year. Pure function (no file read)."""
    table = {row["iata"]: row for row in stations.to_dict("records")}
    for seen_code, known_code in (aliases or {}).items():
        if known_code in table:
            table.setdefault(seen_code, table[known_code])
    return table


def _in_range(df: pd.DataFrame, col: str, start, end) -> pd.DataFrame:
    """Rows with start <= df[col] < end (UTC)."""
    return df[(df[col] >= as_utc(start)) & (df[col] < as_utc(end))]


def read_metar(iata: str, start, end, cfg: dict | None = None) -> pd.DataFrame:
    """METAR reports of one airport (raw/metar/<IATA>.csv, stations.csv code) with
    start <= valid < end (UTC), sorted by time. No file -> empty table (counted by the caller)."""
    path = _raw(cfg) / "metar" / f"{iata}.csv"
    df = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=METAR_COLS)
    df["valid"] = pd.to_datetime(df["valid"], utc=True)      # the file is in UTC: say so
    return _in_range(df, "valid", start, end).sort_values("valid", kind="stable")


def taf_station_ids(icao: str, stations: pd.DataFrame, cfg: dict | None = None) -> list[str]:
    """TAF file ids of one airport: config weather_station_ids[<IATA>]['taf'] if set
    (Palm Beach: KPBI then KDJT, two raw files), otherwise its stations.csv ICAO code."""
    overrides = _cfg(cfg).get("weather_station_ids") or {}
    iata = stations.loc[stations["icao"] == icao, "iata"]
    ids = (overrides.get(iata.iloc[0]) or {}).get("taf") if len(iata) else None
    return list(ids) if ids else [icao]


def taf_files(icao: str, stations: pd.DataFrame, cfg: dict | None = None) -> list[Path]:
    """The TAF files on disk for one airport (empty list = this airport has no TAF)."""
    paths = [_raw(cfg) / "taf" / f"{taf_id}.csv" for taf_id in taf_station_ids(icao, stations, cfg)]
    return [p for p in paths if p.exists()]


def read_taf(icao: str, start, end, cfg: dict | None = None,
             stations: pd.DataFrame | None = None) -> pd.DataFrame:
    """TAF forecast groups of one airport for TAFs issued in start <= valid < end (UTC).

    Reads every TAF file of the airport (taf_station_ids); with two files (Palm Beach) the rows are
    put together and exact repeats dropped (the original `station` is kept). `is_amendment` gets
    an explicit type. File order is kept. No file at all -> empty table (the airport issues no TAF).
    """
    stations = stations if stations is not None else read_stations(cfg)
    parts = [pd.read_csv(path, usecols=TAF_COLS, dtype={"is_amendment": "boolean"})
             for path in taf_files(icao, stations, cfg)]
    df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=TAF_COLS)
    if len(parts) > 1:      # the two Palm Beach files overlap a little: keep each group once
        df = df.drop_duplicates(subset=[c for c in TAF_COLS if c != "station"])
    for col in TAF_TIME_COLS:
        df[col] = pd.to_datetime(df[col], utc=True)
    return _in_range(df, "valid", start, end)


@lru_cache(maxsize=4)
def _gap_lists(raw_dir: str) -> tuple[frozenset, frozenset]:
    """(airports outside the composite, missing image file names) written by download_radar."""
    folder = Path(raw_dir) / "radar_crops"
    out = []
    for name in ["skipped_airports.txt", "missing_files.txt"]:
        path = folder / name
        lines = path.read_text(encoding="utf-8").splitlines() if path.exists() else []
        out.append(frozenset(ln.strip() for ln in lines if ln.strip()))
    return out[0], out[1]


def radar_skipped_airports(cfg: dict | None = None) -> frozenset:
    """Airports outside the radar composite (skipped_airports.txt): they never have a crop."""
    return _gap_lists(str(_raw(cfg)))[0]


@lru_cache(maxsize=64)
def _npz_keys(path: str) -> frozenset:
    """Keys of one daily .npz (reads only the list of keys, not the images); empty if no file."""
    if not Path(path).exists():
        return frozenset()
    with np.load(path) as z:
        return frozenset(z.files)


def _crop_path(hour: pd.Timestamp, cfg: dict | None) -> Path:
    return _raw(cfg) / "radar_crops" / f"{hour:%Y}" / f"{hour:%m}" / f"{hour:%Y%m%d}.npz"


def crop_status(iata: str, hour, cfg: dict | None = None) -> str:
    """Why a crop is or is not on disk, without reading the image: 'ok', 'airport outside radar',
    'image missing on server' or 'not in file'. (When two reasons apply, the airport comes first:
    it never has an image.)"""
    hour = as_utc(hour).floor("h")
    if crop_key(iata, hour) in _npz_keys(str(_crop_path(hour, cfg))):
        return CROP_OK
    skipped, missing = _gap_lists(str(_raw(cfg)))
    product = _cfg(cfg)["radar"]["product"]
    if iata in skipped:
        return CROP_OUTSIDE
    if (f"{product}_{hour:%Y%m%d%H}00.png" in missing
            or f"{product}_{hour:%Y%m%d}_all_wld" in missing):
        return CROP_MISSING_IMAGE
    return CROP_NOT_IN_FILE


def load_crop(iata: str, hour, cfg: dict | None = None) -> tuple[np.ndarray | None, str]:
    """(crop, reason) for one airport at one UTC hour. crop = 384 x 384 uint8 palette values,
    or None with the reason ('airport outside radar', 'image missing on server', 'not in file')."""
    hour = as_utc(hour).floor("h")
    reason = crop_status(iata, hour, cfg)
    if reason != CROP_OK:
        return None, reason
    with np.load(_crop_path(hour, cfg)) as z:
        return z[crop_key(iata, hour)], CROP_OK      # reads this one array from the file


def read_radar_publish_times(cfg: dict | None = None, hourly_only: bool = True) -> pd.DataFrame:
    """raw/radar_publish_times.parquet (src.ingest.radar_publish_times): when each national n0q
    image was written on IEM. Columns stamp_utc (the time in the file name) and published_utc
    (end of the listed minute, UTC). hourly_only: the stamps on the hour (the crops use hourly
    images). An empty table if the file does not exist (every crop then has no publication
    time; the Silver radar log counts them)."""
    path = _raw(cfg) / "radar_publish_times.parquet"
    if not path.exists():
        return pd.DataFrame({"stamp_utc": pd.Series(dtype="datetime64[us, UTC]"),
                             "published_utc": pd.Series(dtype="datetime64[us, UTC]")})
    df = pd.read_parquet(path, columns=["stamp_utc", "published_utc"])
    if hourly_only:
        df = df[df["stamp_utc"].dt.minute.eq(0)]
    return df.reset_index(drop=True)


def read_radar_palette(cfg: dict | None = None) -> np.ndarray | None:
    """The 256 RGB colours of IEM's n0q palette, read from one kept national PNG (debug day of
    config radar.keep_national_days), to draw crops with IEM's colours. None if no PNG is kept."""
    c = _cfg(cfg)
    for day in c["radar"].get("keep_national_days", []):
        d = pd.Timestamp(day)
        folder = _raw(c) / "radar_national" / f"{d:%Y}" / f"{d:%m}" / f"{d:%d}"
        for png in sorted(folder.glob(f"{c['radar']['product']}_*.png")):
            with Image.open(png) as img:            # only the header is read, not the pixels
                if img.mode == "P":
                    return np.array(img.getpalette(), dtype=np.uint8).reshape(-1, 3)[:256]
    return None
