"""Radar crops: pixel positions, crop keys, dBZ values and the frame hours of a flight.

Two special pixel values, never mixed up:
- 0   = no echo: the radar saw nothing = clear sky. Real information for the model.
- 255 = outside the national image (our padding): missing, not weather at all.

No file is read here (src.transform.load.load_crop reads the crops).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.transform.to_utc import as_utc

OUTSIDE = 255     # padding value: "outside the national image" = missing
NO_ECHO = 0       # "the radar saw nothing" = clear sky


def latlon_to_pixel(lat: float, lon: float, wld: list[float]) -> tuple[int, int]:
    """(row, column) of the pixel that contains the point (lat, lon).

    `wld` = the 6 numbers of the .wld file [A, D, B, E, C, F]: lon = C + col * A,
    lat = F + row * E, turned around and rounded to the nearest whole pixel.
    """
    a, _d, _b, e, c, f = wld
    col = int(round((lon - c) / a))
    row = int(round((lat - f) / e))
    return row, col


def cut_crop(img: np.ndarray, row: int, col: int, size: int) -> np.ndarray:
    """Square of `size` pixels centred on (row, col); pixels outside the image get 255."""
    half = size // 2
    out = np.full((size, size), OUTSIDE, dtype=np.uint8)       # start with "outside" everywhere
    r0, c0 = row - half, col - half                            # upper-left corner of the square
    # the part of the square that really is inside the image
    rr0, rr1 = max(r0, 0), min(r0 + size, img.shape[0])
    cc0, cc1 = max(c0, 0), min(c0 + size, img.shape[1])
    if rr0 < rr1 and cc0 < cc1:
        out[rr0 - r0:rr1 - r0, cc0 - c0:cc1 - c0] = img[rr0:rr1, cc0:cc1]
    return out


def crop_key(iata: str, hour) -> str:
    """Key of one crop inside the daily .npz file, e.g. ATL_2025071520 (UTC hour)."""
    return f"{iata}_{as_utc(hour):%Y%m%d%H}"


def crop_to_dbz(arr: np.ndarray) -> np.ndarray:
    """Pixel values -> dBZ (value x 0.5 - 32.5). NaN where there is no intensity to convert:
    255 = outside the image (missing) and 0 = no echo (clear sky, still real information)."""
    dbz = arr.astype(np.float32) * 0.5 - 32.5
    dbz[(arr == OUTSIDE) | (arr == NO_ECHO)] = np.nan
    return dbz


def share_at_least(arr: np.ndarray, dbz_min: float = 40.0) -> float:
    """% of the crop's pixels INSIDE the national image with at least `dbz_min` dBZ.

    An all-0 crop (clear sky everywhere) gives 0.0: we know there is no storm.
    An all-255 crop (nothing inside the image) gives NaN: we know nothing.
    """
    inside = arr != OUTSIDE
    if not inside.any():
        return float("nan")
    strong = crop_to_dbz(arr) >= dbz_min        # NaN is never >= anything: counts as False
    return float(100 * strong.sum() / inside.sum())


NO_ECHO_DBZ = -35.0   # "max dBZ" of a crop with no echo at all: below any real value (-32.0)
CAP_DBZ = 75.0        # isolated artefact pixels go higher: capped here
NEAR_HALF_PX = 20     # 41 x 41 px window around the airport (~ +-11 km north-south)


def _max_dbz(arr: np.ndarray, cap: float) -> float:
    """Highest dBZ among pixels inside the image: NaN if no pixel is inside (we know nothing),
    NO_ECHO_DBZ if no pixel has an echo (clear sky: we know there is nothing), else capped."""
    if not (arr != OUTSIDE).any():
        return float("nan")
    dbz = crop_to_dbz(arr)
    if np.isnan(dbz).all():
        return NO_ECHO_DBZ
    return float(min(np.nanmax(dbz), cap))


def crop_features(arr: np.ndarray, near_half: int = NEAR_HALF_PX, cap: float = CAP_DBZ) -> dict:
    """A few numbers that summarise one crop (Silver radar table; the image model uses pixels).

    share_ge20 / 40 / 50: % of the pixels inside the image with at least 20 / 40 / 50 dBZ
    (share_at_least). max_dbz: highest dBZ of the crop; max_dbz_near: highest dBZ in the
    (2 * near_half + 1)-px square centred on the airport; both capped at `cap`, NO_ECHO_DBZ
    (-35) for "no echo", NaN only when no pixel is inside the image. n_255: pixels outside.
    """
    centre = arr.shape[0] // 2                              # the airport is at (192, 192)
    near = slice(centre - near_half, centre + near_half + 1)
    return {
        "share_ge20": share_at_least(arr, 20.0),
        "share_ge40": share_at_least(arr, 40.0),
        "share_ge50": share_at_least(arr, 50.0),
        "max_dbz": _max_dbz(arr, cap),
        "max_dbz_near": _max_dbz(arr[near, near], cap),
        "n_255": int((arr == OUTSIDE).sum()),
    }


def radar_frame_hours(t_pred, n_frames: int, margin_min: float = 0) -> list[pd.Timestamp]:
    """The UTC hours of the radar frames a flight may use, OLDEST FIRST.

    Newest frame = the latest whole UTC hour <= t_pred - margin_min (an image file is named
    after its hour, HH:00); then the n_frames - 1 hours before it. Never a frame after
    t_pred - margin. margin_min: config availability_margin_minutes.radar.
    """
    newest = (as_utc(t_pred) - pd.Timedelta(minutes=margin_min)).floor("h")
    return [newest - pd.Timedelta(hours=k) for k in reversed(range(n_frames))]
