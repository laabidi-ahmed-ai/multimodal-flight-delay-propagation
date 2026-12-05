"""Silver table silver/radar/radar_features_YYYY_MM.parquet: a few numbers per radar crop.

One row per crop key on disk (e.g. ATL_2025071520): share of pixels >= 20 / 40 / 50 dBZ, max
dBZ of the crop and near the airport, pixels outside the image (crop_radar.crop_features), and
published_utc = when IEM wrote the national image the crop was cut from (NaT = unknown, counted
in the log). Gold uses a frame only if published_utc <= T_pred - margin.radar. The crops stay
in raw/radar_crops, where the image model reads the pixels.

There are millions of crops, so the day files are shared between worker processes. Resumable
per month: a month whose file exists is skipped unless --force.
"""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import pandas as pd

from src.transform import load
from src.transform.crop_radar import crop_features
from src.transform.schemas import RADAR, validate
from src.transform.silver_io import Timer, silver_dir, write_log, write_parquet


def radar_path(cfg: dict, month: str) -> Path:
    return silver_dir(cfg) / "radar" / f"radar_features_{month.replace('-', '_')}.parquet"


def day_features(path: str, crop_px: int) -> pd.DataFrame:
    """Features of every crop of one daily .npz file. Top-level function for worker processes."""
    rows = []
    for key, arr in load.read_crop_day(Path(path)).items():
        if arr.shape != (crop_px, crop_px):     # download_radar never mixes sizes: check it
            raise ValueError(f"{path}: crop {key} is {arr.shape}, expected {crop_px} px")
        airport, hour = key.rsplit("_", 1)          # 'ATL_2025071520' -> 'ATL', '2025071520'
        rows.append({"crop_key": key, "airport": airport, "hour": hour, **crop_features(arr)})
    df = pd.DataFrame(rows)
    df.insert(2, "hour_utc", pd.to_datetime(df.pop("hour"), format="%Y%m%d%H", utc=True))
    return df


def attach_published(features: pd.DataFrame, publish: pd.DataFrame) -> pd.DataFrame:
    """features + published_utc of the hourly national image of each crop (one image -> every
    airport of that hour). NaT when the image has no publication time. Never adds or drops a
    row (many crops to one image)."""
    times = publish[["stamp_utc", "published_utc"]].rename(columns={"stamp_utc": "hour_utc"})
    times["hour_utc"] = times["hour_utc"].astype(features["hour_utc"].dtype)
    out = features.merge(times, on="hour_utc", how="left", validate="many_to_one")
    out["published_utc"] = pd.to_datetime(out["published_utc"], utc=True)
    return out


def build_month(month: str, cfg: dict, pool: ProcessPoolExecutor,
                publish: pd.DataFrame) -> dict:
    """Build, validate and write one month; return its log. publish = hourly publication
    times (load.read_radar_publish_times)."""
    with Timer() as timer:
        files = [str(p) for p in load.radar_day_files(month, cfg)]
        crop_px = cfg["radar"]["crop_px"]
        frames = list(pool.map(day_features, files, [crop_px] * len(files)))
        out = (pd.concat(frames, ignore_index=True)
               .sort_values(["airport", "hour_utc"], ignore_index=True))
        out = attach_published(out, publish)
        validate(RADAR, out, f"radar {month}")
        write_parquet(out, radar_path(cfg, month))
    log = {
        "table": "radar", "month": month, "seconds": timer.seconds, "day_files": len(files),
        "rows_in": len(out),          # crops read (one row out per crop: nothing dropped)
        "rows_out": len(out),
        "airports": int(out["airport"].nunique()),
        "crops_with_255": int((out["n_255"] > 0).sum()),
        "crops_without_image": int(out["max_dbz"].isna().sum()),
        "crops_no_echo": int((out["max_dbz"] == -35).sum()),
        "crops_capped_at_75": int((out["max_dbz"] == 75).sum()),
        "mean_share_ge40": round(float(out["share_ge40"].mean()), 4),
        "crops_without_published": int(out["published_utc"].isna().sum()),
        "crops_published_after_stamp": int((out["published_utc"] - pd.Timedelta(seconds=59)
                                            > out["hour_utc"]).sum()),
    }
    write_log(cfg, "radar", month.replace("-", "_"), log)
    return log


def run(cfg: dict, months: list[str], force: bool, workers: int) -> list[dict]:
    """Build every month of `months` that has radar files (skip finished months unless force)."""
    logs = []
    publish = load.read_radar_publish_times(cfg)
    if publish.empty:
        print("radar: raw/radar_publish_times.parquet missing: every crop gets published_utc = "
              "NaT (run python -m src.ingest.radar_publish_times first)")
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for month in months:
            if not load.radar_day_files(month, cfg):
                continue
            if radar_path(cfg, month).exists() and not force:
                print(f"radar {month}: file exists, skipped (use --force to rebuild)")
                continue
            log = build_month(month, cfg, pool, publish)
            logs.append(log)
            print(f"radar {month}: {log['day_files']} days, {log['rows_in']:,} crops -> "
                  f"{log['rows_out']:,} rows | no image {log['crops_without_image']} | "
                  f"no publication time {log['crops_without_published']} | "
                  f"{log['seconds']} s")
    return logs
