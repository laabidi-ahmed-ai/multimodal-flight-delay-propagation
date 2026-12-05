"""Radar crops as 3-channel images for the Phase 3 image model.

One unit = one airport and three hourly frames (lag2, lag1, lag0 = oldest to newest), stacked
as channels so pretrained 3-channel networks fit. The unit key is the lag0 crop key.

Pixel value -> image value:
1. dBZ = value x 0.5 - 32.5 for 0..254; value 0 (no echo) gives -32.5, so clear sky stays
   information and the scale has no jump;
2. 255 = outside the national image = missing: masked, never clear sky;
3. capped at 75 dBZ (isolated artefact pixels go higher);
4. 384 -> 128 px by the mean of each 3 x 3 block over the unmasked pixels;
5. standardised with one mean / std from training units; masked pixels become 0.

Stored between steps as one byte per pixel (0.5-dBZ steps, 255 = masked). No file is read here.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.transform.crop_radar import CAP_DBZ, OUTSIDE

IMAGE_PX = 128                     # side of the model image
LAGS = (2, 1, 0)                   # channel order: oldest frame first, newest last
DBZ_FLOOR = -32.5                  # dBZ of palette value 0 (no echo)
MASKED_BYTE = 255


def crop_dbz(crop: np.ndarray, cap: float = CAP_DBZ) -> np.ndarray:
    """384 x 384 palette values -> dBZ (float32), NaN where the pixel is outside the image."""
    dbz = np.minimum(crop.astype(np.float32) * 0.5 - 32.5, cap)
    dbz[crop == OUTSIDE] = np.nan
    return dbz


def block_mean(dbz: np.ndarray, out_px: int = IMAGE_PX) -> np.ndarray:
    """Mean of each n x n block (n = side // out_px), ignoring NaN (NaN if the block is all NaN)."""
    side = dbz.shape[0]
    if dbz.shape != (side, side) or side % out_px:
        raise ValueError(f"crop of shape {dbz.shape} cannot be cut into {out_px} x {out_px} "
                         "equal blocks")
    n = side // out_px
    blocks = dbz.reshape(out_px, n, out_px, n)
    inside = ~np.isnan(blocks)
    total = np.where(inside, blocks, 0.0).sum(axis=(1, 3))
    count = inside.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / np.maximum(count, 1), np.nan).astype(np.float32)


def crop_image(crop: np.ndarray, out_px: int = IMAGE_PX) -> np.ndarray:
    """One 384 x 384 crop -> one out_px x out_px dBZ frame (NaN = masked)."""
    return block_mean(crop_dbz(crop), out_px)


def to_bytes(frames: np.ndarray) -> np.ndarray:
    """dBZ frames -> uint8: round((dBZ + 32.5) x 2) (0.5 dBZ steps, 0..215), masked -> 255."""
    out = np.full(frames.shape, MASKED_BYTE, dtype=np.uint8)
    ok = ~np.isnan(frames)
    out[ok] = np.clip(np.rint((frames[ok] - DBZ_FLOOR) * 2), 0, 254).astype(np.uint8)
    return out


def from_bytes(stored: np.ndarray) -> np.ndarray:
    """uint8 frames -> dBZ (float32), 255 -> NaN."""
    dbz = stored.astype(np.float32) / 2 + DBZ_FLOOR
    dbz[stored == MASKED_BYTE] = np.nan
    return dbz


def normalise(frames: np.ndarray, mean: float, std: float) -> tuple[np.ndarray, int]:
    """Standardise frames with the training mean / std; masked pixels become 0.

    Returns (frames, number of masked pixels).
    """
    masked = np.isnan(frames)
    out = ((np.where(masked, mean, frames) - mean) / std).astype(np.float32)
    return out, int(masked.sum())


def fit_scale(train_frames: np.ndarray) -> tuple[float, float]:
    """Mean and standard deviation of the dBZ of TRAINING frames (masked pixels ignored)."""
    values = train_frames[~np.isnan(train_frames)].astype(np.float64)
    if not len(values):
        raise ValueError("no pixel inside the image: cannot fit the radar scale")
    return float(values.mean()), float(values.std() or 1.0)


# ---- units --------------------------------------------------------------------------------------

def lag_keys(lag0_key: str) -> list[str]:
    """The crop keys of a unit, OLDEST FIRST: 'ATL_2025071520' -> ['ATL_2025071518',
    'ATL_2025071519', 'ATL_2025071520'] (hours in UTC; a unit can cross midnight)."""
    airport, stamp = lag0_key.rsplit("_", 1)
    newest = pd.Timestamp(f"{stamp[:8]} {stamp[8:]}:00", tz="UTC")
    return [f"{airport}_{newest - pd.Timedelta(hours=lag):%Y%m%d%H}" for lag in LAGS]


def triple_image(crops: list[np.ndarray], out_px: int = IMAGE_PX) -> np.ndarray:
    """Three 384 x 384 crops, OLDEST FIRST -> (3, out_px, out_px) dBZ frames (NaN = masked)."""
    if len(crops) != len(LAGS):
        raise ValueError(f"a radar unit needs {len(LAGS)} frames, got {len(crops)}")
    return np.stack([crop_image(c, out_px) for c in crops])


def usable_side(statuses) -> bool:
    """An airport's radar is used for a flight only if ALL its frames are 'ok' (Gold
    aux_*_radar_status_lag2 / lag1 / lag0); otherwise that radar is masked for the flight."""
    return all(s == "ok" for s in statuses)
