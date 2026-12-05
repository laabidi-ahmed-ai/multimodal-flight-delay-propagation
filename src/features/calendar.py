"""Calendar features known in advance: signed distance to the nearest major US holiday.

A signed distance, not a 0/1 flag: the days just before and just after a holiday behave very
differently, so "-2" and "+3" must be learned separately (docs/project_plan.md §23).
"""
from __future__ import annotations

import holidays
import numpy as np
import pandas as pd

# The holidays that move many travellers (not every federal holiday: Columbus Day or Veterans
# Day do not change air travel much). Names as written by the `holidays` package.
MAJOR_HOLIDAYS = ("New Year's Day", "Memorial Day", "Independence Day", "Labor Day",
                  "Thanksgiving Day", "Christmas Day")
CLIP_DAYS = 7


def major_holidays(years) -> pd.DatetimeIndex:
    """The real holiday dates of these years (not the observed day off: travel follows the day)."""
    table = holidays.US(years=list(years))
    days = [day for day, name in table.items() if name in MAJOR_HOLIDAYS]
    return pd.DatetimeIndex(sorted(pd.Timestamp(d) for d in days))


def days_to_holiday(dates: pd.Series, holiday_dates: pd.DatetimeIndex,
                    clip: int = CLIP_DAYS) -> pd.Series:
    """Signed days from each date to the nearest holiday, clipped to [-clip, +clip].

    -2 = two days before, +3 = three days after, 0 = the holiday; on a tie the earlier holiday
    wins. `holiday_dates` must cover the years around the dates (early January needs the
    Christmas before).
    """
    days = pd.to_datetime(dates).dt.normalize().to_numpy(dtype="datetime64[D]")
    hol = holiday_dates.normalize().to_numpy(dtype="datetime64[D]")
    if len(hol) == 0 or len(days) == 0:
        return pd.Series(clip, index=dates.index, dtype="int64")
    diff = (days[:, None] - hol[None, :]).astype("int64")      # date - holiday, in days
    # nearest by absolute value; on a tie argmin keeps the first column = the earlier holiday
    nearest = diff[np.arange(len(days)), np.abs(diff).argmin(axis=1)]
    return pd.Series(np.clip(nearest, -clip, clip), index=dates.index, dtype="int64")
