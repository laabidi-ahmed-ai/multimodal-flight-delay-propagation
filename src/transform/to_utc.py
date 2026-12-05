"""BTS local clock times -> UTC, with flags instead of guesses.

Pure functions: no file is read here. Time zones come from a mapping {airport code: zone name},
e.g. {"ATL": "America/New_York"}, built from raw/stations.csv by load.airport_lookup.

Rules (Golden rule 1: every time in UTC before any join):
- A clock time must be text of 1-4 digits giving 00:00-23:59, or exactly "2400" (= 00:00 of
  the next day). Numbers, "", spaces, "1260", "2500" are refused, never repaired.
- A daylight-saving hour (nonexistent in March, ambiguous in November) is never guessed.
- One-flight functions (to_utc) raise ValueError; column functions (to_utc_series) give NaT,
  and time_issue_series says why: "invalid", "no_time_zone", "dst_ambiguous",
  "dst_nonexistent", or "" (no problem). When several apply, the first in that order wins.
- Scheduled arrival = scheduled departure (UTC) + CRSElapsedTime: a duration has no time zone,
  so this avoids both the overnight trap and the destination-time-zone trap.
"""
from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import UTC
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

UTC_DTYPE = "datetime64[ns, UTC]"   # one fixed type for every UTC column we create


def as_utc(when) -> pd.Timestamp:
    """Text, date or timestamp -> UTC-aware timestamp ('2025-07-15' -> 2025-07-15 00:00+00:00).

    A value without a time zone is DECLARED to be UTC; a value with one is CONVERTED to UTC.
    """
    ts = pd.Timestamp(when)
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def valid_hhmm(s) -> bool:
    """True if `s` is a clock-time TEXT: 1 to 4 digits giving 00:00-23:59 once padded with
    leading zeros ('659' -> '0659' = 06:59), or exactly '2400'.

    False for anything else: '', spaces, NaN, None, malformed text, and numbers (930):
    BTS times are read as text, and a number has already lost its leading zeros.
    """
    if not isinstance(s, str):                 # NaN, None, int, float... are not text
        return False
    if s == "2400":                            # midnight at the END of the day: allowed
        return True
    # Check the ORIGINAL text first. Padding first would be a trap: "".zfill(4) == "0000".
    if not re.fullmatch(r"[0-9]{1,4}", s):
        return False
    s = s.zfill(4)                             # "659" -> "0659"
    return int(s[:2]) <= 23 and int(s[2:]) <= 59


def local_time_issue(local, zone: str) -> str:
    """'' if the local clock time happens exactly once in `zone`, 'dst_ambiguous' if it happens
    twice (November), 'dst_nonexistent' if it never happens (March)."""
    naive = pd.Timestamp(local).to_pydatetime()            # plain datetime, no zone yet
    first = naive.replace(tzinfo=ZoneInfo(zone), fold=0)   # "the first time the clock shows it"
    second = naive.replace(tzinfo=ZoneInfo(zone), fold=1)  # "the second time"
    if first.utcoffset() == second.utcoffset():
        return ""                                          # normal time: one moment only
    # Next to a clock change: go to UTC and back. Same clock time again -> it exists (twice).
    back = first.astimezone(UTC).astimezone(ZoneInfo(zone)).replace(tzinfo=None)
    return "dst_ambiguous" if back == naive else "dst_nonexistent"


def local_clock(flight_date, hhmm_str) -> pd.Timestamp:
    """Date + 'HHMM' text -> local clock time (no time zone attached).

    ValueError if the date is missing or the time is not a valid clock-time text.
    """
    if flight_date is None or pd.isna(flight_date):
        raise ValueError("missing flight date")
    if not valid_hhmm(hhmm_str):                 # checks the ORIGINAL value, before padding
        raise ValueError(f"invalid clock time {hhmm_str!r}: expected text of 1-4 digits "
                         "giving 00:00-23:59, or exactly '2400' (numbers are not accepted)")
    hhmm = hhmm_str.zfill(4)
    # Midnight of the date + hours + minutes. "2400" lands on 00:00 of the next day by itself.
    return (pd.Timestamp(flight_date).normalize()
            + pd.Timedelta(hours=int(hhmm[:2]), minutes=int(hhmm[2:])))


def _zone_of(code, tz_by_iata: Mapping[str, str]) -> str | None:
    """Zone name of one airport code; None if the code (or its zone) is unknown."""
    zone = tz_by_iata.get(code) if isinstance(code, str) else None
    return zone if isinstance(zone, str) and zone else None


def to_utc(flight_date, hhmm_str, iata: str, tz_by_iata: Mapping[str, str]) -> pd.Timestamp:
    """Local clock time 'HHMM' at airport `iata` on `flight_date` -> UTC timestamp.

    Raises ValueError for a missing date, an invalid time, an unknown time zone, or a
    daylight-saving hour (nonexistent in March, ambiguous in November): never guessed.
    """
    local = local_clock(flight_date, hhmm_str)
    zone = _zone_of(iata, tz_by_iata)
    if zone is None:
        raise ValueError(f"no time zone known for airport {iata!r}")
    issue = local_time_issue(local, zone)
    if issue:
        raise ValueError(f"{local:%Y-%m-%d %H:%M} at {iata} ({zone}) is {issue}: "
                         "not converted, never guessed")
    # The zone NAME picks the summer or winter offset of that date; then convert to UTC.
    return local.tz_localize(ZoneInfo(zone)).tz_convert("UTC")


def _valid_rows(dates: pd.Series, hhmm: pd.Series) -> tuple[pd.Series, pd.Series]:
    """(dates as datetimes at midnight, True/False 'date present and time valid') per row."""
    days = pd.to_datetime(dates, errors="coerce").dt.normalize()   # bad text -> NaT -> flagged
    ok = hhmm.map(valid_hhmm).astype(bool) & days.notna()
    return days, ok


def local_clock_series(dates: pd.Series, hhmm: pd.Series) -> pd.Series:
    """local_clock for whole columns (same index in and out).

    Invalid time or missing date -> NaT.
    """
    days, ok = _valid_rows(dates, hhmm)
    # Invalid rows get a harmless "0000" so the arithmetic cannot fail; .where(ok) puts NaT back.
    text = hhmm.where(ok, "0000").astype(str).str.zfill(4)
    local = (days
             + pd.to_timedelta(text.str[:2].astype(int), unit="h")
             + pd.to_timedelta(text.str[2:].astype(int), unit="m"))
    return local.where(ok)


def to_utc_series(dates: pd.Series, hhmm: pd.Series, iata: pd.Series,
                  tz_by_iata: Mapping[str, str]) -> pd.Series:
    """to_utc for whole columns (same index in and out). Where to_utc would raise, this gives NaT;
    time_issue_series says why. Empty input -> empty output; unknown airports -> NaT."""
    # Work on positions 0..n-1 (reset_index), so a strange index cannot break the assignment.
    local = local_clock_series(dates, hhmm).reset_index(drop=True)
    zone = iata.reset_index(drop=True).map(lambda code: _zone_of(code, tz_by_iata))
    out = pd.Series(pd.NaT, index=local.index, dtype=UTC_DTYPE)    # NaT until converted
    for name, part in local.groupby(zone):          # all rows of one zone together
        # "NaT" = missing, not a guess, for the 2 special daylight-saving hours of a year.
        in_zone = part.dt.tz_localize(ZoneInfo(name), ambiguous="NaT", nonexistent="NaT")
        out.loc[part.index] = in_zone.dt.tz_convert("UTC")
    out.index = dates.index                          # back to the caller's index
    return out


def time_issue_series(dates: pd.Series, hhmm: pd.Series, iata: pd.Series, utc: pd.Series,
                      tz_by_iata: Mapping[str, str]) -> pd.Series:
    """Why each UTC time in `utc` is missing: 'invalid' (bad time or missing date),
    'no_time_zone', 'dst_ambiguous', 'dst_nonexistent', or '' when there is no problem."""
    days, ok = _valid_rows(dates, hhmm)
    zone = iata.map(lambda code: _zone_of(code, tz_by_iata))
    issue = pd.Series("", index=dates.index, dtype=object)
    issue[~ok] = "invalid"
    issue[ok & zone.isna()] = "no_time_zone"
    # Whatever is still missing can only be a daylight-saving hour: a handful of rows a year,
    # checked one by one (by position, so duplicate index labels cannot confuse it).
    for pos in np.flatnonzero((utc.isna() & issue.eq("")).to_numpy()):
        local = local_clock(days.iloc[pos], hhmm.iloc[pos])
        issue.iloc[pos] = local_time_issue(local, zone.iloc[pos])
    return issue


def usable_duration(minutes: pd.Series) -> pd.Series:
    """True where a scheduled duration (minutes) can be used: a finite number above 0."""
    m = pd.to_numeric(minutes, errors="coerce")
    # np.isfinite is False for NaN (missing) and for +-infinity, so one test covers both.
    return pd.Series(np.isfinite(m.to_numpy(dtype=float)), index=m.index) & (m > 0)


def scheduled_arrival_utc(dep_utc: pd.Series, elapsed_min: pd.Series) -> pd.Series:
    """Scheduled arrival (UTC) = scheduled departure (UTC) + CRSElapsedTime minutes.

    NaT where the departure is missing or the duration is not usable (no guess).
    """
    m = pd.to_numeric(elapsed_min, errors="coerce")
    return dep_utc + pd.to_timedelta(m.where(usable_duration(m)), unit="m")


def t_pred(dep_utc, hours: float):
    """Prediction moment = scheduled departure (UTC) - `hours`.

    `hours` = config t_pred_hours_before_departure. Works on one timestamp or a whole column.
    """
    return dep_utc - pd.Timedelta(hours=hours)


def utc_to_local_series(utc: pd.Series, iata: pd.Series,
                        tz_by_iata: Mapping[str, str]) -> pd.Series:
    """UTC timestamps -> local clock time at each row's airport (zone dropped after converting,
    so rows of different zones fit in one column). Unknown airport or empty input -> NaT / empty."""
    when = utc.reset_index(drop=True)
    zone = iata.reset_index(drop=True).map(lambda code: _zone_of(code, tz_by_iata))
    out = pd.Series(pd.NaT, index=when.index, dtype="datetime64[ns]")
    for name, part in when.groupby(zone):
        out.loc[part.index] = part.dt.tz_convert(ZoneInfo(name)).dt.tz_localize(None)
    out.index = utc.index
    return out


def arrival_date_shift(arr_local: pd.Series, dates: pd.Series) -> pd.Series:
    """Local arrival date - FlightDate, in whole days: 0 same date, 1 next date (overnight),
    -1 previous date (westward across the date line, e.g. GUM -> HNL). NaN if unknown."""
    days = pd.to_datetime(dates, errors="coerce").dt.normalize()
    return (arr_local.dt.normalize() - days).dt.days


def arrival_check(dates: pd.Series, crs_arr: pd.Series, arr_local: pd.Series) -> pd.DataFrame:
    """Compare our arrival `arr_local` (destination clock) with CRSArrTime put on the closest day.

    day_shift: whole days between them; diff_min: minutes left once the date is lined up
    (0 = the clocks agree; NaN if CRSArrTime is invalid). A plausibility check, not a proof
    of the arrival date (a duration wrong by exactly 24 h passes it).
    """
    bts_clock = local_clock_series(dates, crs_arr)      # CRSArrTime placed on the flight date
    gap_min = (arr_local - bts_clock).dt.total_seconds() / 60
    day_shift = (gap_min / 1440).round()                # closest whole number of days
    return pd.DataFrame({"day_shift": day_shift, "diff_min": gap_min - 1440 * day_shift})
