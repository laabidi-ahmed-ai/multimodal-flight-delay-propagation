"""METAR text -> numbers and flags, and the leakage-safe METAR join.

Pure functions: no file is read here (src.transform.load.read_metar reads the reports).
"""
from __future__ import annotations

import re

import pandas as pd
from metar import Metar

from src.transform.to_utc import as_utc

NAN = float("nan")
FEATURES = ["wind_kt", "gust_kt", "vis_sm", "ceiling_ft",
            "ts_in_weather", "ts_in_remarks", "thunderstorm", "precip"]
# Thunderstorm hints in the remarks, as separate words (\b = word border):
# TS, CB (storm cloud), LTG... (lightning: LTGICCG, LTGCG...), TSB12 / TSE44 (thunderstorm
# began / ended at minute 12 / 44; also chained forms like TSB1154E09).
TS_IN_REMARKS = re.compile(r"\b(TS|CB|LTG\w*|TS[BE]\d[\dBE]*)\b")


def decode(raw: str, when: pd.Timestamp | None = None) -> Metar.Metar:
    """Parse one raw report with the python-metar library ("strict" mode: raises on a bad group).

    A report holds only the day and the time, so the month and year come from `when`
    (the `valid` column). Without `when` we give January 2024: a 31-day month accepts any
    day number; the DATE of the result is then wrong and must not be used.
    """
    month, year = (when.month, when.year) if when is not None else (1, 2024)
    return Metar.Metar(raw, month=month, year=year)


def parse_metar_features(raw: str) -> dict:
    """Raw METAR -> numbers and flags. Never raises: an unreadable report gives NaN everywhere
    and parse_ok = False, so that failures can be counted (Golden rule 5).

    gust_kt / ceiling_ft are NaN when there is no gust / no ceiling: information, not a hole.
    """
    try:
        obs = decode(raw)
        if obs.station_id is None:                 # e.g. an empty text
            raise ValueError("no station found")
        # Cloud layers are (cover, height, cloud type). The ceiling is the lowest layer that
        # covers more than half of the sky: BKN, OVC, or VV (sky hidden, vertical visibility).
        layers = [height.value("FT") for cover, height, _type in obs.sky
                  if cover in ("BKN", "OVC", "VV") and height is not None]
        # Weather groups are (intensity, description, precipitation, obscuration, other):
        # "-TSRA" -> ("-", "TS", "RA", None, None); "VCTS" -> ("VC", "TS", "", None, None).
        ts_in_weather = any("TS" in (description or "")
                            for _i, description, _p, _o, _x in obs.weather)
        precip = any(bool(precipitation) for _i, _d, precipitation, _o, _x in obs.weather)
        _body, _sep, remarks = raw.partition(" RMK ")      # everything after RMK = remarks
        ts_in_remarks = TS_IN_REMARKS.search(remarks) is not None
        return {
            "wind_kt": obs.wind_speed.value("KT") if obs.wind_speed is not None else NAN,
            "gust_kt": obs.wind_gust.value("KT") if obs.wind_gust is not None else NAN,
            "vis_sm": obs.vis.value("SM") if obs.vis is not None else NAN,
            "ceiling_ft": min(layers) if layers else NAN,
            "ts_in_weather": ts_in_weather,
            "ts_in_remarks": ts_in_remarks,
            "thunderstorm": ts_in_weather or ts_in_remarks,
            "precip": precip,
            "parse_ok": True,
        }
    except Exception:       # any error at all: the caller goes on, the failure is counted
        return {**dict.fromkeys(FEATURES, NAN), "parse_ok": False}


def last_metar_at_or_before(reports: pd.DataFrame, when, margin_min: float = 0):
    """The latest report with valid <= when - margin_min (a row), or None if there is none.

    `when` is T_pred. `margin_min` = minutes a report needs before it can really be used
    (config availability_margin_minutes.metar; 0 = the written rule "at or before T_pred").
    A report exactly at the cut-off time is allowed. If two reports share the latest time
    (a duplicate that Silver will remove), the last one in file order is returned.
    """
    cutoff = as_utc(when) - pd.Timedelta(minutes=margin_min)
    earlier = reports[reports["valid"] <= cutoff]
    if earlier.empty:
        return None
    return earlier.sort_values("valid", kind="stable").iloc[-1]
