"""Airport traffic and the network state at T_pred (Gold features; the SQL is in sql/gold/).

Pure reference functions: sql/gold/network.sql re-implements known_late_at for every flight at
once, and tests/test_gold.py checks that both agree (parity test).
"""
from __future__ import annotations

import pandas as pd

from src.transform.to_utc import as_utc

LATE_MIN = 15          # "late" = at least 15 minutes, the DepDel15 definition of BTS
NETWORK_WINDOW_H = 2   # network state: flights scheduled to leave in [T_pred - 2 h, T_pred)


def known_late_at(flight, t_pred, late_min: float = LATE_MIN) -> bool:
    """True if, at T_pred, this OTHER flight is already known to be >= late_min minutes late.

    - It has left by T_pred (actual departure = scheduled + DepDelay <= T_pred): late if its
      DepDelay >= late_min.
    - It has not left by T_pred (a cancelled flight never leaves): late once T_pred is at least
      late_min minutes past its scheduled departure.
    A flight that leaves after T_pred never counts by its real delay: at T_pred only "it has not
    left yet" is known. The Cancelled flag itself is never used (its time is unknown).
    """
    t = as_utc(t_pred)
    sched_dep, dep_delay = flight["sched_dep_utc"], flight["DepDelay"]
    left = (flight["Cancelled"] != 1 and pd.notna(dep_delay)
            and sched_dep + pd.Timedelta(minutes=float(dep_delay)) <= t)
    if left:
        return bool(dep_delay >= late_min)
    return bool(t - sched_dep >= pd.Timedelta(minutes=late_min))
