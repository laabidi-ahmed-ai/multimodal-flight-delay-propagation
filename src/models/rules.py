"""The simple rules every model must beat (docs/project_plan.md, Phase 2 step 2.4).

- constant: the training median delay (minutes) and the training share of late flights. It
  knows nothing about the flight: the floor of every comparison.
- naive upstream: "this flight leaves as late as its aircraft is known to be at T_pred". The
  delay already known upstream depends on where the previous leg is at T_pred:
      arrived                    -> its arrival delay      (x_prev_arr_delay)
      in the air                 -> its departure delay    (x_prev_dep_delay)
      late, still on the ground  -> the delay known so far (x_prev_known_min_delay)
      anything else              -> 0 (not due yet, broken link, no previous leg, no data)
- naive + buffer: the same, minus the slack of the scheduled ground time. An aircraft needs
  about TURN_MIN minutes on the ground; the rest of the buffer can absorb a late arrival:
      max(0, upstream - (x_buffer_min - TURN_MIN)), buffer missing -> no slack.

Only x_ inputs are read (all known at T_pred), so the rules are leak-free like the models. The
score used for ROC-AUC is the predicted delay itself.

- no-weather lookup (Phase 3 reference, fit_lookup / predict_lookup): the training late rate
  and median delay per group (origin + destination + local hour), smoothed toward the overall
  values. It shows how much "where and when" alone predicts, without any weather.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TURN_MIN = 30           # minutes an aircraft is assumed to need on the ground at least
UPSTREAM_SOURCE = {     # previous-leg status at T_pred -> the input holding the known delay
    "arrived": "x_prev_arr_delay",
    "in the air": "x_prev_dep_delay",
    "late, still on the ground": "x_prev_known_min_delay",
}


def constant_delay(train_delay: pd.Series) -> float:
    """The training median delay (minutes): the best single guess for the absolute error."""
    return float(np.nanmedian(train_delay))


def constant_rate(train_late: pd.Series) -> float:
    """The training share of flights late by 15 min or more."""
    return float(np.nanmean(train_late))


def upstream_delay(rows: pd.DataFrame) -> np.ndarray:
    """The delay (minutes) already known upstream of each flight at T_pred (0 if none)."""
    out = np.zeros(len(rows), dtype="float64")
    status = rows["x_prev_status"]
    for value, column in UPSTREAM_SOURCE.items():
        mask = status.eq(value).fillna(False).to_numpy(dtype=bool)
        out[mask] = rows.loc[mask, column].fillna(0).to_numpy(dtype="float64")
    return out


LOOKUP_M = 50           # pseudo-flights pulling a small group toward the overall values


def fit_lookup(train: pd.DataFrame, keys, m: float = LOOKUP_M) -> dict:
    """A no-weather reference (Phase 3, encoder-rule addendum): the training late rate and
    median delay of each group of `keys` (e.g. origin + destination + local hour), smoothed
    toward the overall values with m pseudo-flights: (n x group value + m x overall) / (n + m).
    Fitted on training rows only."""
    keys = list(keys)
    overall_rate = constant_rate(train["y_dep_del15"])
    overall_median = constant_delay(train["y_dep_delay"])
    grouped = train.groupby(keys, observed=True, dropna=False)
    stats = pd.DataFrame({"n": grouped.size(), "late": grouped["y_dep_del15"].sum(),
                          "median": grouped["y_dep_delay"].median()})
    stats["rate"] = (stats["late"] + m * overall_rate) / (stats["n"] + m)
    stats["minutes"] = (stats["n"] * stats["median"] + m * overall_median) / (stats["n"] + m)
    return {"keys": keys, "m": m, "overall_rate": overall_rate,
            "overall_median": overall_median,
            "table": stats[["n", "rate", "minutes"]].reset_index()}


def predict_lookup(lookup: dict, rows: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(predicted minutes, predicted late rate) of each row, in row order; a group never seen
    in training gets the overall training values."""
    found = rows[lookup["keys"]].merge(lookup["table"], on=lookup["keys"], how="left",
                                       validate="many_to_one")
    minutes = found["minutes"].fillna(lookup["overall_median"]).to_numpy(dtype="float64")
    rate = found["rate"].fillna(lookup["overall_rate"]).to_numpy(dtype="float64")
    return minutes, rate


def upstream_with_buffer(rows: pd.DataFrame, turn_min: float = TURN_MIN) -> np.ndarray:
    """max(0, upstream - (scheduled buffer - turn_min)); a missing buffer gives no slack."""
    slack = (rows["x_buffer_min"].astype("float64") - turn_min).fillna(0).to_numpy()
    return np.maximum(0.0, upstream_delay(rows) - slack)
