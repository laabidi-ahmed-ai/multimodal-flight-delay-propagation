"""Tests of src/transform/to_utc.py: local BTS clock times -> UTC, flags instead of guesses.

Hand-made inputs only (no file of data_dir is read), so CI can run them.
"""
import numpy as np
import pandas as pd
import pytest

from src.transform.to_utc import (
    arrival_date_shift,
    local_clock,
    scheduled_arrival_utc,
    t_pred,
    time_issue_series,
    to_utc,
    to_utc_series,
    usable_duration,
    utc_to_local_series,
    valid_hhmm,
)

# A tiny time-zone table, like the one built from stations.csv.
TZ = {
    "ATL": "America/New_York", "JFK": "America/New_York", "BHM": "America/Chicago",
    "PHX": "America/Phoenix", "HNL": "Pacific/Honolulu", "GUM": "Pacific/Guam",
}


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def flights(rows: list[tuple]) -> pd.DataFrame:
    """Hand-made flights: (FlightDate, Origin, Dest, CRSDepTime, CRSElapsedTime)."""
    df = pd.DataFrame(rows, columns=["FlightDate", "Origin", "Dest", "CRSDepTime",
                                     "CRSElapsedTime"])
    df["FlightDate"] = pd.to_datetime(df["FlightDate"])
    return df


# ---- one flight: to_utc --------------------------------------------------------------------

def test_utc_conversion():
    """ATL 14:30 local on 15 July (summer time, UTC-4) = 18:30 UTC."""
    assert to_utc("2025-07-15", "1430", "ATL", TZ) == utc("2025-07-15 18:30")


def test_utc_winter():
    """ATL 14:30 local on 15 January (winter time, UTC-5) = 19:30 UTC."""
    assert to_utc("2025-01-15", "1430", "ATL", TZ) == utc("2025-01-15 19:30")


def test_2400_handling():
    """'2400' = midnight at the END of the day = 00:00 of the next day."""
    assert to_utc("2025-07-15", "2400", "ATL", TZ) == to_utc("2025-07-16", "0000", "ATL", TZ)
    assert to_utc("2025-07-15", "2400", "ATL", TZ) == utc("2025-07-16 04:00")


def test_phoenix_has_no_dst():
    """Arizona keeps UTC-7 all year: same UTC time in July and in January."""
    assert to_utc("2025-07-15", "1430", "PHX", TZ) == utc("2025-07-15 21:30")
    assert to_utc("2025-01-15", "1430", "PHX", TZ) == utc("2025-01-15 21:30")


@pytest.mark.parametrize("good", ["659", "0659", "0000", "2359", "2400"])
def test_valid_clock_texts_accepted(good):
    assert valid_hhmm(good)


@pytest.mark.parametrize("bad", ["", "  ", " 659", "1260", "2500", "2401", "12:3", 930, None,
                                 float("nan"), "12345"])
def test_invalid_clock_texts_rejected(bad):
    """Refused, never repaired: '1260' must not become 13:00, 930 (a number) is not text."""
    assert not valid_hhmm(bad)
    with pytest.raises(ValueError):
        to_utc("2025-07-15", bad, "ATL", TZ)


def test_dst_ambiguous_refused_scalar():
    """01:30 on 2 Nov 2025 happens twice in Atlanta (clocks go back): never guessed."""
    with pytest.raises(ValueError, match="dst_ambiguous"):
        to_utc("2025-11-02", "0130", "ATL", TZ)


def test_dst_nonexistent_refused_scalar():
    """02:30 on 9 Mar 2025 never happens in Atlanta (clocks jump forward): never guessed."""
    with pytest.raises(ValueError, match="dst_nonexistent"):
        to_utc("2025-03-09", "0230", "ATL", TZ)


def test_unknown_airport_refused_scalar():
    with pytest.raises(ValueError, match="no time zone"):
        to_utc("2025-07-15", "1430", "XXX", TZ)


def test_missing_flight_date_refused_scalar():
    with pytest.raises(ValueError, match="missing flight date"):
        local_clock(pd.NaT, "1430")


# ---- whole columns: to_utc_series + time_issue_series ---------------------------------------

def convert(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    dep = to_utc_series(df["FlightDate"], df["CRSDepTime"], df["Origin"], TZ)
    issue = time_issue_series(df["FlightDate"], df["CRSDepTime"], df["Origin"], dep, TZ)
    return dep, issue


def test_dst_hours_in_series_give_nat_and_flag():
    df = flights([("2025-11-02", "ATL", "JFK", "0130", 120.0),
                  ("2025-03-09", "ATL", "JFK", "0230", 120.0),
                  ("2025-03-09", "PHX", "JFK", "0230", 120.0)])      # Arizona: no change
    dep, issue = convert(df)
    assert issue.tolist() == ["dst_ambiguous", "dst_nonexistent", ""]
    assert dep.isna().tolist() == [True, True, False]


def test_invalid_texts_in_series_give_nat_and_flag():
    df = flights([("2025-07-15", "ATL", "JFK", hhmm, 120.0)
                  for hhmm in ["", "1260", "2500", "2400", "1430"]])
    dep, issue = convert(df)
    assert issue.tolist() == ["invalid", "invalid", "invalid", "", ""]
    assert dep.iloc[3] == utc("2025-07-16 04:00")


def test_series_equals_scalar():
    df = flights([("2025-07-15", "ATL", "JFK", "1430", 120.0),
                  ("2025-01-15", "ATL", "JFK", "0659", 120.0),
                  ("2025-07-15", "PHX", "JFK", "2400", 120.0),
                  ("2025-07-15", "HNL", "GUM", "1425", 460.0)])
    dep, issue = convert(df)
    one_by_one = [to_utc(d, t, a, TZ) for d, t, a in
                  zip(df["FlightDate"], df["CRSDepTime"], df["Origin"], strict=True)]
    assert dep.tolist() == one_by_one
    assert issue.eq("").all()


def test_empty_batch():
    """An empty batch gives an empty answer, not an error (pd.concat([]) used to fail)."""
    df = flights([])
    dep, issue = convert(df)
    assert len(dep) == 0 and len(issue) == 0
    assert len(utc_to_local_series(dep, df["Dest"], TZ)) == 0


def test_all_unknown_airports():
    df = flights([("2025-07-15", "XXX", "YYY", "1430", 120.0),
                  ("2025-07-15", "ZZZ", "YYY", "0900", 120.0)])
    dep, issue = convert(df)
    assert dep.isna().all()
    assert issue.eq("no_time_zone").all()
    assert utc_to_local_series(dep, df["Dest"], TZ).isna().all()


def test_missing_flight_date_in_series():
    df = flights([(None, "ATL", "JFK", "1430", 120.0), ("2025-07-15", "ATL", "JFK", "1430", 120.0)])
    dep, issue = convert(df)
    assert issue.tolist() == ["invalid", ""]
    assert pd.isna(dep.iloc[0]) and dep.iloc[1] == utc("2025-07-15 18:30")


def test_index_is_kept():
    """Output rows keep the caller's index, even a non-default one."""
    df = flights([("2025-07-15", "ATL", "JFK", "1430", 120.0),
                  ("2025-07-15", "PHX", "JFK", "1430", 120.0)]).set_axis([10, 5])
    dep, _issue = convert(df)
    assert dep.index.tolist() == [10, 5]
    assert dep.loc[5] == utc("2025-07-15 21:30")


# ---- arrivals and overnight (by LOCAL DATE, not by comparing two clocks) --------------------

def arrival_shift(df: pd.DataFrame) -> pd.Series:
    dep, _issue = convert(df)
    arr = scheduled_arrival_utc(dep, df["CRSElapsedTime"])
    arr_local = utc_to_local_series(arr, df["Dest"], TZ)
    return arrival_date_shift(arr_local, df["FlightDate"])


def test_overnight_arrival():
    """ATL 23:00 + 130 min = 01:10 the NEXT local day at JFK."""
    df = flights([("2025-07-15", "ATL", "JFK", "2300", 130.0)])
    assert arrival_shift(df).tolist() == [1]


def test_overnight_by_local_date_date_line():
    """HNL 14:25 -> GUM 18:05: arrival clock is LATER, yet it lands on the NEXT date (date line).
    GUM 07:00 -> HNL: lands on the PREVIOUS local date."""
    df = flights([("2025-07-15", "HNL", "GUM", "1425", 460.0),
                  ("2025-07-15", "GUM", "HNL", "0700", 420.0)])
    assert arrival_shift(df).tolist() == [1, -1]


def test_westward_same_date_although_clock_earlier():
    """ATL 09:43 (Eastern) -> BHM 09:37 (Central) after 54 min: same morning, not overnight."""
    df = flights([("2025-07-06", "ATL", "BHM", "0943", 54.0)])
    dep, _issue = convert(df)
    arr_local = utc_to_local_series(scheduled_arrival_utc(dep, df["CRSElapsedTime"]),
                                    df["Dest"], TZ)
    assert arr_local.iloc[0] == pd.Timestamp("2025-07-06 09:37")
    assert arrival_date_shift(arr_local, df["FlightDate"]).tolist() == [0]


def test_unusable_duration_gives_no_arrival():
    minutes = pd.Series([120.0, np.nan, np.inf, 0.0, -5.0])
    assert usable_duration(minutes).tolist() == [True, False, False, False, False]
    dep = pd.Series([utc("2025-07-15 18:30")] * 5)
    arr = scheduled_arrival_utc(dep, minutes)
    assert arr.iloc[0] == utc("2025-07-15 20:30")
    assert arr.iloc[1:].isna().all()


# ---- the prediction moment ------------------------------------------------------------------

def test_t_pred_is_departure_minus_2h():
    assert t_pred(utc("2025-07-01 19:00"), 2) == utc("2025-07-01 17:00")
    # across midnight UTC
    assert t_pred(utc("2025-07-02 01:00"), 2) == utc("2025-07-01 23:00")
    col = t_pred(pd.Series([utc("2025-07-01 19:00")]), 2)
    assert col.iloc[0] == utc("2025-07-01 17:00")
