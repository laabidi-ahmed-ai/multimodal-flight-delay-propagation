"""Data of the replay demo (app/streamlit_app.py): what the frozen models predicted 2 hours before
departure for a test-month flight, next to what really happened.

Reads, never writes, and computes no prediction:
- report_errors.analysis_frame: the saved test predictions of the production average, XGBoost and
  the fusion, with a few Gold details (scored once in Phase 4 part 3);
- a few more Gold test columns (scheduled times, radar crop keys and status, the aircraft's next
  flight), read through report_errors.read_gold_test, the read-only reader of the test rows;
- the production model's thresholds from the freeze (results_dir/phase4_freeze.json);
- one flight's METAR / TAF texts from <phase3_dir>/test_months/units/ (pyarrow filters, one flight);
- one radar crop from the raw daily files (load.load_crop), drawn on a dBZ colour scale.

The Streamlit file only lays out the page; everything it shows comes from here.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from src.ingest.utils import load_config
from src.models import report_errors, test_inputs
from src.models.report_errors import production_thresholds  # noqa: F401  (used by the app)
from src.transform import load
from src.transform.crop_radar import OUTSIDE, crop_to_dbz

REPLAY_NOTE = ("Replay of the test months (March–August 2026): predictions made by frozen models "
               "2 hours before departure, scored once; nothing is computed live.")

# Gold test columns added to the analysis frame (read once, with the frame)
EXTRA_GOLD = ["id_flight_key", "id_sched_dep_utc", "id_t_pred", "aux_next_flight_key",
              "aux_next_label_issue", "id_o_crop_key_lag0", "id_d_crop_key_lag0",
              "aux_o_radar_status_lag0", "aux_d_radar_status_lag0", "x_net_n_flights",
              "x_d_metar_ts_weather", "x_d_metar_ts_remarks", "x_o_taf_ts_max_prob",
              "x_d_taf_ts_max_prob", "x_d_radar_share_ge40", "x_d_radar_max_dbz_near"]

GREEN, ORANGE, RED = "green", "orange", "red"
RISK_ICON = {GREEN: "🟢", ORANGE: "🟠", RED: "🔴"}
RISK_WORD = {GREEN: "low", ORANGE: "watch", RED: "alert"}

# dBZ colour scale of the radar images: one blue hue, light -> dark with intensity; bins
# [edge, next edge). Below the first edge (and no echo) = white; outside the image = grey.
DBZ_EDGES = (5, 20, 30, 40, 50, 60)
DBZ_COLOURS = ("#cce3fd", "#9dc8f7", "#6aabf1", "#338ced", "#1b64be", "#0e3d7e")
NO_ECHO_COLOUR = "#ffffff"
OUTSIDE_COLOUR = "#9c9c9c"

RADAR_REASONS = {
    load.CROP_OUTSIDE: "the airport is outside the US radar composite",
    load.CROP_MISSING_IMAGE: "the national radar image is missing on the archive "
                             "(the April 2026 gap)",
    load.CROP_NOT_IN_FILE: "no crop was downloaded for this hour",
    "published after T_pred": "the image was published after T_pred, so the model could not "
                              "know it",
}

CAUSE_LABELS = report_errors.CAUSES


# ---- the frame of every test flight ----------------------------------------------------------

def load_frame(cfg: dict | None = None) -> pd.DataFrame:
    """One row per test flight: the analysis frame of notebook 07 + EXTRA_GOLD (same flights)."""
    cfg = cfg or load_config()
    frame = report_errors.analysis_frame(cfg)
    extra = report_errors.read_gold_test(cfg, EXTRA_GOLD)
    out = frame.merge(extra, on="id_flight_key", how="left", validate="one_to_one")
    if len(out) != len(frame) or out["id_t_pred"].isna().any():
        raise ValueError("the extra Gold columns do not cover every test flight")
    out["id_date"] = pd.to_datetime(out["id_date"]).dt.date
    out["local_time"] = local_departures(out["id_flight_key"])
    return out


def local_departures(keys: pd.Series) -> pd.Series:
    """Vectorised local_departure: the last 4 characters of every key as HH:MM."""
    hhmm = keys.astype(str).str.rsplit("|", n=1).str[-1].str.zfill(4)
    return hhmm.str[:2] + ":" + hhmm.str[2:]


# ---- flight keys -----------------------------------------------------------------------------

def parse_flight_key(key) -> dict | None:
    """'2026-04-01|WN|418|ATL|MCI|1500' -> date, airline, number ('' if BTS has none), origin,
    dest, local HH:MM (scheduled, local time of the origin). None for a missing key."""
    if key is None or pd.isna(key):
        return None
    parts = str(key).split("|")
    if len(parts) != 6:
        raise ValueError(f"not a flight key: {key!r}")
    date, airline, number, origin, dest, hhmm = parts
    hhmm = hhmm.zfill(4)
    return {"date": date, "airline": airline, "number": number, "origin": origin, "dest": dest,
            "local_time": f"{hhmm[:2]}:{hhmm[2:]}"}


def local_departure(key) -> str:
    """Scheduled local departure HH:MM, from the last part of the flight key."""
    parsed = parse_flight_key(key)
    return parsed["local_time"] if parsed else ""


def flight_label(key) -> str:
    """'WN 418 ATL → MCI' (no number when BTS has none)."""
    p = parse_flight_key(key)
    if p is None:
        return ""
    name = f"{p['airline']} {p['number']}".strip()
    return f"{name} {p['origin']} → {p['dest']}"


def next_flight_text(key) -> str:
    """The aircraft's next flight (as flown), e.g. 'WN 974 MCI → LAS, 2026-04-01 at 17:05 local'."""
    p = parse_flight_key(key)
    if p is None:
        return "no next flight of this aircraft in the data"
    return f"{flight_label(key)}, {p['date']} at {p['local_time']} local"


# ---- colours from the frozen thresholds --------------------------------------------------------

def risk_colours(chances, thresholds: dict) -> np.ndarray:
    """green below cheapest_cost, orange in [cheapest_cost, best_f1), red at or above best_f1."""
    c = np.asarray(chances, dtype="float64")
    low, alert = thresholds["cheapest_cost"], thresholds["best_f1"]
    if not low <= alert:
        raise ValueError("the cheapest-cost threshold must not exceed the best-F1 threshold")
    return np.select([c >= alert, c >= low], [RED, ORANGE], GREEN).astype(object)


def risk_colour(chance: float, thresholds: dict) -> str:
    return str(risk_colours([chance], thresholds)[0])


def chance_text(p) -> str:
    """A chance as shown on the page: '24 %', or one decimal near the ends ('99.5 %', '0.4 %').

    Rounding to whole percents would show 0.9952 as '100 %', which reads as certainty: '100 %'
    and '0 %' appear only for a chance of exactly 1 or 0; anything closer to the ends than one
    decimal can show is written '> 99.9 %' / '< 0.1 %'.
    """
    if p is None or pd.isna(p):
        return "–"
    p = float(p)
    if p >= 1:
        return "100 %"
    if p <= 0:
        return "0 %"
    if 0.01 <= p < 0.99:
        return f"{100 * p:.0f} %"
    text = f"{100 * p:.1f}"
    if text == "100.0":
        return "> 99.9 %"
    if text == "0.0":
        return "< 0.1 %"
    return f"{text} %"


def legend_text(thresholds: dict) -> list[str]:
    low, alert = thresholds["cheapest_cost"], thresholds["best_f1"]
    return [f"{RISK_ICON[GREEN]} low: chance under {low:.0%} (cheapest-cost threshold)",
            f"{RISK_ICON[ORANGE]} watch: {low:.0%} to {alert:.0%}",
            f"{RISK_ICON[RED]} alert: {alert:.0%} or more (best-F1 threshold)"]


# ---- one day, one hub ------------------------------------------------------------------------

def storm_days(frame: pd.DataFrame, hub: str) -> list:
    """Dates with a thunderstorm at the hub that day (aux_origin_storm_day: browsing only)."""
    part = frame[(frame["id_origin"] == hub) & frame["aux_origin_storm_day"].astype(bool)]
    return sorted(part["id_date"].unique())


def day_flights(frame: pd.DataFrame, date, hub: str) -> pd.DataFrame:
    """The hub's test flights of one date (local date of departure), by local departure time."""
    part = frame[(frame["id_date"] == date) & (frame["id_origin"] == hub)]
    return part.sort_values(["local_time", "id_flight_key"], kind="mergesort")


def day_table(day: pd.DataFrame, thresholds: dict) -> pd.DataFrame:
    """The day's flights as shown: flight, destination, local time, chance, minutes, colour."""
    colours = risk_colours(day["late_average"], thresholds)
    return pd.DataFrame({
        "flight": [flight_label(k) for k in day["id_flight_key"]],
        "destination": day["id_dest"].astype(str).to_numpy(),
        "local departure": day["local_time"].to_numpy(),
        "chance of 15+ min": (100 * day["late_average"].to_numpy()).round(1),
        "predicted minutes (median)": day["pred_average"].to_numpy().round(0),
        "risk": [f"{RISK_ICON[c]} {RISK_WORD[c]}" for c in colours],
    }, index=day["id_flight_key"].to_numpy())


def day_summary(day: pd.DataFrame) -> dict:
    """Flights, share late (15+ min), MAE of the production average and of XGBoost."""
    y = day["y_dep_delay"].to_numpy(dtype="float64")
    if not len(y):
        return {"flights": 0, "late_share": np.nan, "mae_average": np.nan, "mae_xgboost": np.nan}
    return {"flights": int(len(y)),
            "late_share": float(day["y_dep_del15"].astype(float).mean()),
            "mae_average": float(np.abs(y - day["pred_average"].to_numpy(float)).mean()),
            "mae_xgboost": float(np.abs(y - day["pred_xgboost"].to_numpy(float)).mean())}


# ---- one flight: what the model knew at T_pred -------------------------------------------------

def _num(row, col):
    v = row.get(col) if hasattr(row, "get") else row[col]
    return None if v is None or pd.isna(v) else float(v)


def previous_leg_text(row) -> str:
    """The previous leg as the inputs saw it at T_pred (no aircraft-swap detail: analysis only)."""
    status = str(row["x_prev_status"])
    dep, arr, known = (_num(row, c) for c in ("x_prev_dep_delay", "x_prev_arr_delay",
                                               "x_prev_known_min_delay"))
    if status == "in the air":
        return f"in the air, left {dep:+.0f} min vs schedule" if dep is not None else status
    if status == "arrived":
        # both delays: the models read both, and one can hide the other (left early, landed late)
        if arr is None:
            return f"arrived, left {dep:+.0f} min vs schedule" if dep is not None else status
        left = "" if dep is None else f" (left {dep:+.0f} min)"
        return f"arrived, {arr:+.0f} min vs schedule{left}"
    if status == "late, still on the ground":
        return (f"still on the ground, at least {known:.0f} min late" if known is not None
                else status)
    if status == "broken link":
        return "no valid previous leg (broken link)"
    if status == "no previous leg":
        return "no previous leg (first flight of this aircraft in the data)"
    return status


def known_inputs(row) -> list[tuple[str, str]]:
    """(label, value) of the main inputs, all known 2 hours before departure."""
    def minutes(col, fmt="{:.0f} min", none="none"):
        v = _num(row, col)
        return none if v is None else fmt.format(v)

    def flag(col):
        v = _num(row, col)
        return "unknown" if v is None else ("yes" if v else "no")

    share, n_net = _num(row, "x_net_late_share"), _num(row, "x_net_n_flights")
    net = ("no departure in the 2 hours before T_pred" if share is None else
           f"{share:.0%} of {n_net:.0f} departures" if n_net is not None else f"{share:.0%}")
    return [
        ("previous leg of the aircraft", previous_leg_text(row)),
        ("planned ground time (buffer)", minutes("x_buffer_min",
                                                 none="none (no valid previous leg)")),
        ("position in the aircraft's chain", minutes("x_chain_leg_number", "leg {:.0f}")),
        ("largest delay known on the chain", minutes("x_chain_max_known_delay",
                                                     "{:+.0f} min", "nothing known yet")),
        ("origin: departures already known 15+ min late", net),
        ("origin METAR: thunderstorm now", flag("x_o_metar_ts_weather")),
        ("origin METAR: thunderstorm in the remarks", flag("x_o_metar_ts_remarks")),
        ("origin TAF: thunderstorm forecast at departure", flag("x_o_taf_ts")),
        ("destination METAR: thunderstorm now", flag("x_d_metar_ts_weather")),
        ("destination TAF: thunderstorm forecast at arrival", flag("x_d_taf_ts")),
        ("origin radar: share of the crop at 40+ dBZ", minutes("x_o_radar_share_ge40",
                                                              "{:.2f} %", "no image")),
        ("destination radar: share of the crop at 40+ dBZ", minutes("x_d_radar_share_ge40",
                                                                   "{:.2f} %", "no image")),
    ]


def bts_after_flight(row) -> list[tuple[str, str]]:
    """What BTS recorded after the flight (analysis only, never a model input)."""
    causes = report_errors.bts_causes(row)
    out = [(f"cause: {name}", f"{minutes:,.0f} min") for name, minutes in causes]
    if not out:
        out = [("causes", "none recorded (BTS fills them only for delays of 15+ min)")]
    arr = _num(row, "aux_ArrDelay")
    out.append(("arrival delay", "unknown" if arr is None else f"{arr:+,.0f} min"))
    reason = row.get("aux_prev_break_reason_sched") if hasattr(row, "get") else None
    if reason is not None and not pd.isna(reason):
        out.append(("previous link break reason (schedule)", str(reason).replace("_", " ")))
    return out


def three_models_text(row) -> str:
    """'average 12 min / 31 % · XGBoost 9 min / 28 % · fusion 15 min / 33 %'."""
    names = {"average": "average (production)", "xgboost": "XGBoost", "fusion": "fusion"}
    return " · ".join(f"{names[m]} {row[f'pred_{m}']:.0f} min / {chance_text(row[f'late_{m}'])}"
                      for m in ("average", "xgboost", "fusion"))


# ---- one flight: weather texts ----------------------------------------------------------------

UNIT_SLOTS = (("origin", "METAR", "o_metar"), ("origin", "TAF", "o_taf"),
              ("destination", "METAR", "d_metar"), ("destination", "TAF", "d_taf"))


def units_dir(cfg: dict) -> Path:
    return Path(cfg["phase3_dir"]) / test_inputs.TEST_FOLDER / "units"


def _rows_where(path: Path, column: str, value: str, columns) -> pd.DataFrame:
    return pq.read_table(path, columns=list(columns), filters=[(column, "=", value)]).to_pandas()


def weather_texts(cfg: dict, flight_key: str) -> list[dict]:
    """The flight's four weather slots: side, kind, unit key, decoded and raw text (None when
    the slot is empty for the model: no report / no TAF usable at T_pred)."""
    folder = units_dir(cfg)
    slots = _rows_where(folder / "flight_units.parquet", "id_flight_key", flight_key,
                        ["id_flight_key", *[c for _, _, c in UNIT_SLOTS]])
    if len(slots) != 1:
        raise ValueError(f"{len(slots)} unit rows for {flight_key}")
    row = slots.iloc[0]
    out = []
    for side, kind, col in UNIT_SLOTS:
        key = row[col]
        item = {"side": side, "kind": kind, "unit_key": None, "decoded": None, "raw": None}
        if key is not None and not pd.isna(key):
            table = "metar_units.parquet" if kind == "METAR" else "taf_units.parquet"
            text = _rows_where(folder / table, "unit_key", key, ["unit_key", "decoded", "raw"])
            if len(text) != 1:
                raise ValueError(f"{len(text)} rows for unit {key}")
            item.update(unit_key=key, decoded=text["decoded"].iloc[0], raw=text["raw"].iloc[0])
        out.append(item)
    return out


# ---- one flight: radar images -----------------------------------------------------------------

def _hex_rgb(colour: str) -> np.ndarray:
    return np.array([int(colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def crop_rgb(crop: np.ndarray) -> np.ndarray:
    """384 x 384 palette values -> RGB on the dBZ scale (crop_radar.crop_to_dbz): no echo or
    under the first edge white, each [edge, next edge) bin one blue step, 255 grey."""
    dbz = crop_to_dbz(crop)
    rgb = np.empty((*crop.shape, 3), dtype=np.uint8)
    rgb[:] = _hex_rgb(NO_ECHO_COLOUR)
    level = np.searchsorted(np.array(DBZ_EDGES, dtype=np.float32), np.nan_to_num(dbz, nan=-99),
                            side="right")          # 0 = below the first edge
    for i, colour in enumerate(DBZ_COLOURS, start=1):
        rgb[level == i] = _hex_rgb(colour)
    rgb[crop == OUTSIDE] = _hex_rgb(OUTSIDE_COLOUR)
    return rgb


def mark_airport(rgb: np.ndarray, half: int = 6, colour: str = "#191919") -> np.ndarray:
    """A copy of the image with a small cross on the airport (the crop centre)."""
    out = rgb.copy()
    r, c = rgb.shape[0] // 2, rgb.shape[1] // 2
    ink = _hex_rgb(colour)
    out[r - 1:r + 1, c - half:c + half] = ink
    out[r - half:r + half, c - 1:c + 1] = ink
    return out


def dbz_legend() -> list[tuple[str, str]]:
    """(colour, label) of the radar colour scale, weakest first."""
    edges = list(DBZ_EDGES)
    out = [(NO_ECHO_COLOUR, f"no echo / under {edges[0]} dBZ")]
    for i, colour in enumerate(DBZ_COLOURS):
        hi = edges[i + 1] if i + 1 < len(edges) else None
        out.append((colour, f"{edges[i]}–{hi} dBZ" if hi else f"{edges[i]}+ dBZ"))
    out.append((OUTSIDE_COLOUR, "outside the radar image"))
    return out


def parse_crop_key(key: str) -> tuple[str, pd.Timestamp]:
    """'ATL_2026040120' -> ('ATL', 2026-04-01 20:00 UTC)."""
    iata, stamp = str(key).rsplit("_", 1)
    return iata, pd.Timestamp(f"{stamp[:8]} {stamp[8:10]}:00", tz="UTC")


def radar_image(cfg: dict, crop_key, status) -> dict:
    """The newest radar frame the model could use at T_pred, as RGB, or the reason it has none.
    Gold's frame status decides first (a frame published after T_pred is never shown as known);
    then the crop is read from the raw daily file."""
    if crop_key is None or pd.isna(crop_key):
        return {"rgb": None, "hour": None, "reason": "no radar frame for this flight"}
    iata, hour = parse_crop_key(crop_key)
    status = "not in file" if status is None or pd.isna(status) else str(status)
    if status != load.CROP_OK:
        return {"rgb": None, "hour": hour, "reason": RADAR_REASONS.get(status, status)}
    crop, reason = load.load_crop(iata, hour, cfg)
    if crop is None:
        return {"rgb": None, "hour": hour, "reason": RADAR_REASONS.get(reason, reason)}
    return {"rgb": mark_airport(crop_rgb(crop)), "hour": hour, "reason": None}


def flight_row(frame: pd.DataFrame, flight_key: str) -> pd.Series:
    rows = frame[frame["id_flight_key"] == flight_key]
    if len(rows) != 1:
        raise KeyError(f"{len(rows)} rows for {flight_key}")
    return rows.iloc[0]
