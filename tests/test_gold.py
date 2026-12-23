"""Tests of the Gold layer (sql/gold/ + src/transform/gold.py).

Hand-made inputs only (no data_dir file is read), so CI can run them, except the tests marked
@pytest.mark.data at the end (they read the real Gold files and are skipped without them).
Where SQL re-implements a src function, a parity test compares both on the same rows:
link_rules / link_rules_at_t_pred, previous_leg_status_at_t_pred, known_delay_at,
known_late_at, last_metar_at_or_before, latest_taf_at_or_before + taf_groups_at,
radar_frame_hours.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.features.calendar import days_to_holiday, major_holidays
from src.features.rotation import (
    break_reason,
    known_delay_at,
    link_rules,
    link_rules_at_t_pred,
    previous_leg_status_at_t_pred,
)
from src.features.traffic import known_late_at
from src.transform import gold
from src.transform.build_gold import radar_publication_checks
from src.transform.crop_radar import radar_frame_hours
from src.transform.parse_metar import last_metar_at_or_before
from src.transform.parse_taf import (
    latest_taf_at_or_before,
    taf_groups_at,
    taf_groups_in_order,
    taf_kind,
)
from src.transform.schemas import (
    AUX_COLS,
    GOLD_COLUMNS,
    GOLD_PREFIXES,
    LABEL_FILTERS,
    PREV_REASONS,
    gold_schema,
    ts_before_t_pred,
    validate,
)
from src.transform.silver_io import connect
from src.transform.silver_taf import fix_periods, parse_groups, products_and_groups
from src.transform.to_utc import UTC_DTYPE

NAN = float("nan")
MARGINS0 = {"metar": 0, "taf": 0, "radar": 0}
CFG = {"availability_margin_minutes": MARGINS0, "radar": {"frames_before_t_pred": 3},
       "chain_break_ground_time_hours": 4, "t_pred_hours_before_departure": 2,
       "event_days": []}
AIRPORTS = pd.DataFrame({
    "airport_id": [10397, 12478, 13303, 10721, 13198, 12889],
    "station": ["ATL", "JFK", "MIA", "BOS", "MCI", "LAS"],
    "airportsdata_code": ["ATL", "JFK", "MIA", "BOS", "MCI", "LAS"],
    "tz": ["America/New_York"] * 4 + ["America/Chicago", "America/Los_Angeles"],
    "is_hub": [True, True, False, False, False, True],
})
AIRPORT_ID = dict(zip(AIRPORTS["station"], AIRPORTS["airport_id"], strict=True))


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture
def con():
    return connect()


# ---- hand-made Silver rows --------------------------------------------------------------------

def leg(origin: str, dest: str, dep: str, minutes=60, *, tail="N1", number=1, airline="DL",
        dep_delay=0.0, arr_delay="same", cancelled=0, diverted=0, split="train") -> dict:
    """One Silver flight row. dep = scheduled UTC departure; minutes=None -> no arrival time
    (invalid duration). arr_delay 'same' = as dep_delay. Cancelled -> no delays; diverted ->
    no arrival delay (as in BTS)."""
    dep_t = utc(dep)
    arr_t = dep_t + pd.Timedelta(minutes=minutes) if minutes is not None else pd.NaT
    if arr_delay == "same":
        arr_delay = dep_delay
    if cancelled:
        dep_delay = arr_delay = NAN
    if diverted:
        arr_delay = NAN
    day = dep_t.tz_localize(None).normalize()
    return {
        "flight_key": f"{day:%Y-%m-%d}|{airline}|{number}|{origin}|{dest}|{dep_t:%H%M}",
        "FlightDate": day, "Reporting_Airline": airline,
        "Flight_Number_Reporting_Airline": number, "tail": tail, "tail_raw": tail,
        "Origin": origin, "Dest": dest, "OriginAirportID": AIRPORT_ID[origin],
        "DestAirportID": AIRPORT_ID[dest], "CRSDepTime": f"{dep_t:%H%M}",
        "CRSArrTime": f"{arr_t:%H%M}" if minutes is not None else None,
        "CRSElapsedTime": float(minutes) if minutes is not None else NAN, "Distance": 500.0,
        "Cancelled": float(cancelled), "Diverted": float(diverted),
        "sched_dep_utc": dep_t, "sched_arr_utc": arr_t,
        "time_quality": "ok" if minutes is not None else "invalid_duration",
        "split": split, "y_DepDelay": dep_delay,
        "y_DepDel15": NAN if pd.isna(dep_delay) else float(dep_delay >= 15),
        "aux_ArrDelay": arr_delay, "aux_ArrDel15": NAN if pd.isna(arr_delay) else 0.0,
        "aux_DepTime": "0000", "aux_ArrTime": "0000", "aux_TaxiOut": 10.0,
        "aux_WheelsOff": "0000", **{c: NAN for c in AUX_COLS[6:11]},
        "aux_CancellationCode": "B" if cancelled else None,
    }


def flights_table(rows: list[dict]) -> pd.DataFrame:
    """Rows -> a typed Silver-like table, in the given (file) order."""
    df = pd.DataFrame(rows)
    df["Flight_Number_Reporting_Airline"] = df["Flight_Number_Reporting_Airline"].astype("Int64")
    for col in ["sched_dep_utc", "sched_arr_utc"]:
        df[col] = pd.to_datetime(df[col], utc=True).astype(UTC_DTYPE)
    for col in ["tail", "tail_raw", "CRSArrTime", "aux_CancellationCode"]:
        df[col] = df[col].astype("str")
    df["is_hub_departure"] = df["Origin"].isin(AIRPORTS.loc[AIRPORTS["is_hub"], "station"])
    df["src_row"] = np.arange(len(df))
    df["row_order"] = df["src_row"]
    return df


def metar_table(rows: list[tuple]) -> pd.DataFrame:
    """(station, UTC time, wind_kt, thunderstorm at the airport, parse_ok) -> Silver METAR."""
    df = pd.DataFrame(rows, columns=["station", "valid", "wind_kt", "ts_in_weather", "parse_ok"])
    df["valid"] = pd.to_datetime(df["valid"], utc=True).astype(UTC_DTYPE)
    df["station"] = df["station"].astype("str")
    df["metar"] = df["station"].radd("K").astype("str") + " TEST"
    for col in ["gust_kt", "vis_sm", "ceiling_ft"]:
        df[col] = np.where(df["parse_ok"], 10.0, NAN)
    df["wind_kt"] = df["wind_kt"].where(df["parse_ok"]).astype(float)
    for col in ["ts_in_weather", "ts_in_remarks", "precip"]:
        df[col] = df[col if col in df else "ts_in_weather"].where(df["parse_ok"]).astype("boolean")
    df["parse_ok"] = df["parse_ok"].astype(bool)
    df["is_special"] = False
    df["maintenance"] = False
    return df


def empty_taf() -> dict:
    products = pd.DataFrame({"station": pd.Series(dtype="str"),
                             "issued": pd.Series(dtype=UTC_DTYPE),
                             "product_id": pd.Series(dtype="str"),
                             "kind": pd.Series(dtype="str")})
    groups = pd.DataFrame({
        "station": pd.Series(dtype="str"), "product_id": pd.Series(dtype="str"),
        "issued": pd.Series(dtype=UTC_DTYPE), "is_base": pd.Series(dtype=bool),
        "g_from": pd.Series(dtype=UTC_DTYPE), "g_until": pd.Series(dtype=UTC_DTYPE),
        "beyond_horizon": pd.Series(dtype=bool), "period_bad": pd.Series(dtype=bool),
        **{c: pd.Series(dtype=float) for c in ["wind_kt", "gust_kt", "vis_sm", "ceiling_ft"]},
        "ts": pd.Series(dtype=bool), "precip": pd.Series(dtype=bool),
        "prob": pd.Series(dtype=float)})
    return {"products": products, "groups": groups,
            "taf_stations": pd.DataFrame({"station": pd.Series(dtype="str")})}


def radar_table(rows: list[tuple]) -> pd.DataFrame:
    """(station, UTC hour, share >= 40 dBZ[, publication time of the image]) -> Silver radar
    features. Without a publication time, published_utc is empty (= unknown: frame used)."""
    rows = [tuple(r) + (None,) * (4 - len(r)) for r in rows]
    df = pd.DataFrame(rows, columns=["airport", "hour_utc", "share_ge40", "published_utc"])
    df["hour_utc"] = pd.to_datetime(df["hour_utc"], utc=True).astype(UTC_DTYPE)
    df["published_utc"] = pd.to_datetime(df["published_utc"], utc=True).astype(UTC_DTYPE)
    df["airport"] = df["airport"].astype("str")
    df["crop_key"] = (df["airport"] + "_" + df["hour_utc"].dt.strftime("%Y%m%d%H")).astype("str")
    df["share_ge20"] = df["share_ge40"] * 2
    df["share_ge40"] = df["share_ge40"].astype(float)
    df["max_dbz_near"] = -35.0
    return df


def run_gold(con, rows, month, metar_rows=(), taf=None, radar_rows=(), cfg=CFG):
    """Every Gold step on hand-made tables (as build_gold does on Silver). -> (gold, frames)."""
    weather = {"metar": metar_table(list(metar_rows)), **(taf or empty_taf())}
    return gold.gold_month(con, month, flights_table(rows), AIRPORTS, weather,
                           radar_table(list(radar_rows)), cfg, lambda s, h: "not in file")


def as_src(row: dict) -> dict:
    """A Silver row with the column names the src/features functions read (DepDelay, ArrDelay)."""
    return {**row, "DepDelay": row["y_DepDelay"], "ArrDelay": row["aux_ArrDelay"]}


def by_key(df: pd.DataFrame, key_col: str = "flight_key") -> dict:
    return {row[key_col]: row for _, row in df.iterrows()}


def none_if_nan(value):
    return None if value is None or pd.isna(value) else value


# ---- link rules: SQL vs src --------------------------------------------------------------------

LINK_CASES = {   # tail: (previous leg, this leg)
    "valid": (leg("JFK", "ATL", "2025-07-15 08:00", 120), leg("ATL", "MIA", "2025-07-15 11:00")),
    "mismatch": (leg("JFK", "BOS", "2025-07-15 08:00", 120), leg("ATL", "MIA", "2025-07-15 11:00")),
    "cancelled": (leg("JFK", "ATL", "2025-07-15 08:00", 120, cancelled=1),
                  leg("ATL", "MIA", "2025-07-15 11:00")),
    "diverted": (leg("JFK", "ATL", "2025-07-15 08:00", 120, diverted=1),
                 leg("ATL", "MIA", "2025-07-15 11:00")),
    "too_long": (leg("JFK", "ATL", "2025-07-15 08:00", 120), leg("ATL", "MIA", "2025-07-15 15:00")),
    "exactly_4h": (leg("JFK", "ATL", "2025-07-15 08:00", 120),
                   leg("ATL", "MIA", "2025-07-15 14:00")),
    "too_short": (leg("JFK", "ATL", "2025-07-15 08:00", 120),
                  leg("ATL", "MIA", "2025-07-15 10:10")),
    "exactly_20min": (leg("JFK", "ATL", "2025-07-15 08:00", 120),
                      leg("ATL", "MIA", "2025-07-15 10:20")),
    "overlap": (leg("JFK", "ATL", "2025-07-15 08:00", 120), leg("ATL", "MIA", "2025-07-15 09:30")),
    "unknown": (leg("JFK", "ATL", "2025-07-15 08:00", None), leg("ATL", "MIA", "2025-07-15 11:00")),
}


def link_rows() -> list[dict]:
    rows = []
    for tail, (prev, this) in LINK_CASES.items():
        rows += [{**prev, "tail": tail, "flight_key": f"p_{tail}"},
                 {**this, "tail": tail, "flight_key": f"t_{tail}"}]
    return rows


def test_link_rules_sql_matches_src(con):
    legs = by_key(gold.build_legs(con, flights_table(link_rows()), threshold_h=4))
    expected_full = {"valid": None, "mismatch": "airport_mismatch", "cancelled": "prev_cancelled",
                     "diverted": "prev_diverted", "too_long": "ground_too_long",
                     "exactly_4h": None, "too_short": "ground_too_short",
                     "exactly_20min": None, "overlap": "ground_too_short",
                     "unknown": "ground_unknown"}
    for tail, (prev, this) in LINK_CASES.items():
        sql = legs[f"t_{tail}"]
        full, known = link_rules(prev, this, 4), link_rules_at_t_pred(prev, this, 4)
        assert none_if_nan(sql["break_reason_full"]) == break_reason(full) == expected_full[tail]
        assert none_if_nan(sql["break_reason_sched"]) == break_reason(known), tail
        assert (pd.isna(sql["ground_h"]) and pd.isna(full["ground_h"])) or \
            sql["ground_h"] == pytest.approx(full["ground_h"]), tail
        assert sql["prev_key"] == f"p_{tail}"
    # cancelled / diverted break the full rule only: the inputs do not know them at T_pred
    assert pd.isna(legs["t_cancelled"]["break_reason_sched"])
    assert pd.isna(legs["t_diverted"]["break_reason_sched"])


def test_rotation_order(con):
    """Legs come in a shuffled file order and cross midnight: neighbours follow scheduled UTC
    departure (ties: scheduled arrival, then file order)."""
    rows = [
        leg("ATL", "JFK", "2025-07-16 01:30", 120, number=3),    # red-eye after midnight
        leg("JFK", "ATL", "2025-07-15 20:00", 120, number=1),
        leg("ATL", "LAS", "2025-07-15 22:30", 60, number=2),
        leg("LAS", "ATL", "2025-07-16 06:00", 60, number=4),
        leg("ATL", "BOS", "2025-07-16 06:00", 30, number=5),     # same departure, earlier arrival
    ]
    legs = gold.build_legs(con, flights_table(rows), threshold_h=4)
    order = legs.sort_values("tail_pos")["flight_key"].tolist()
    numbers = [int(k.split("|")[2]) for k in order]
    assert numbers == [1, 2, 3, 5, 4]
    keyed = legs.set_index("flight_key")
    for key, row in keyed.iterrows():
        if pd.notna(row["prev_key"]):
            assert keyed.loc[row["prev_key"], "sched_dep_utc"] <= row["sched_dep_utc"], key
            assert keyed.loc[row["prev_key"], "next_key"] == key


# ---- previous leg at T_pred: SQL vs src ---------------------------------------------------------

def prev_case(dep_of_this: str, **prev_changes):
    """Previous leg JFK -> ATL 10:00 -> 11:00 UTC (60 min), this leg ATL -> MIA at dep_of_this
    (T_pred = 2 h before)."""
    return (leg("JFK", "ATL", "2025-07-15 10:00", 60, **prev_changes),
            leg("ATL", "MIA", f"2025-07-15 {dep_of_this}", 60))


STATUS_CASES = {   # tail: (case, expected status)
    "not_due": (prev_case("11:30"), "not due yet"),                          # T_pred 09:30
    "in_air": (prev_case("12:30"), "in the air"),                            # T_pred 10:30
    "early": (prev_case("12:30", dep_delay=-5.0), "in the air"),
    "late_ground": (prev_case("12:30", dep_delay=45.0), "late, still on the ground"),
    "arrived": (prev_case("13:30", dep_delay=10.0), "arrived"),              # T_pred 11:30
    "arrived_at_t_pred": (prev_case("13:30", dep_delay=0.0, arr_delay=30.0), "arrived"),
    "still_flying": (prev_case("13:30", dep_delay=30.0, arr_delay=45.0), "in the air"),
    "cancelled_due": (prev_case("12:30", cancelled=1), "late, still on the ground"),
    "cancelled_not_due": (prev_case("11:30", cancelled=1), "not due yet"),
    "diverted": (prev_case("13:30", diverted=1), "in the air"),
    "no_delay_data": (prev_case("12:30", dep_delay=NAN, arr_delay=NAN), "no delay data"),
}


def status_rows() -> list[dict]:
    rows = []
    for tail, ((prev, this), _status) in STATUS_CASES.items():
        rows += [{**prev, "tail": tail, "flight_key": f"p_{tail}"},
                 {**this, "tail": tail, "flight_key": f"t_{tail}"}]
    return rows


def test_previous_leg_status_sql_matches_src(con):
    flights = flights_table(status_rows())
    legs = gold.build_legs(con, flights, threshold_h=4)
    month_flights = flights[flights["is_hub_departure"]].reset_index(drop=True)
    deps = by_key(gold.build_departures(con, month_flights, legs, AIRPORTS, t_pred_h=2))
    for tail, ((prev, _this), expected) in STATUS_CASES.items():
        row = deps[f"t_{tail}"]
        ref = previous_leg_status_at_t_pred(as_src(prev), row["t_pred"])
        assert row["prev_status"] == ref["status"] == expected, tail
        assert bool(row["has_prev"]), tail
        assert none_if_nan(row["prev_dep_delay_known"]) == ref.get("dep_delay_min"), tail
        assert none_if_nan(row["prev_arr_delay_known"]) == ref.get("arr_delay_min"), tail
        assert none_if_nan(row["prev_known_min_delay"]) == ref.get("known_min_delay_min"), tail
    # the full rule (aux_) still breaks the cancelled / diverted links
    assert deps["t_cancelled_due"]["prev_status_full"] == "broken link"
    assert deps["t_diverted"]["prev_break_reason_full"] == "prev_diverted"


def test_prev_values_absent_when_unknown(con):
    """A value that is not known at T_pred is NULL in Gold, never filled, even though BTS has
    it: in the air -> no arrival delay; late on the ground -> no delays; not due -> nothing."""
    out, _ = run_gold(con, status_rows(), "2025-07")
    g = out.set_index("id_flight_key")
    in_air = g.loc["t_in_air"]
    assert in_air["x_prev_dep_delay"] == 0 and pd.isna(in_air["x_prev_arr_delay"])
    late = g.loc["t_late_ground"]
    assert pd.isna(late["x_prev_dep_delay"]) and pd.isna(late["x_prev_arr_delay"])
    assert late["x_prev_known_min_delay"] == 30          # T_pred 10:30 - scheduled 10:00
    not_due = g.loc["t_not_due"]
    assert not_due[["x_prev_dep_delay", "x_prev_arr_delay", "x_prev_known_min_delay"]].isna().all()
    assert pd.isna(not_due["ts_prev"])
    arrived = g.loc["t_arrived"]
    assert (arrived["x_prev_dep_delay"], arrived["x_prev_arr_delay"]) == (10, 10)
    assert arrived["ts_prev"] == utc("2025-07-15 11:10")  # the moment it landed
    validate(gold_schema(MARGINS0), out, "hand-made gold")


def test_aircraft_swap_details_are_not_inputs(con):
    """BTS Tail_Number is the aircraft that really flew: an overlap (scheduled buffer < 0) or a
    previous leg at another airport mostly means an aircraft swap, maybe decided after T_pred.
    The inputs only see 'broken link': no break reason in any x_ column and no buffer; the
    details stay in aux_ (analysis only). A valid link keeps its buffer."""
    rows = []
    for tail in ["valid", "overlap", "mismatch"]:
        prev, this = LINK_CASES[tail]
        rows += [{**prev, "tail": tail, "flight_key": f"p_{tail}"},
                 {**this, "tail": tail, "flight_key": f"t_{tail}"}]
    out, _ = run_gold(con, rows, "2025-07")
    validate(gold_schema(MARGINS0), out, "hand-made gold")
    g = out.set_index("id_flight_key")
    valid = g.loc["t_valid"]                               # lands 10:00, leaves 11:00
    assert valid["x_has_prev"] and valid["x_buffer_min"] == valid["aux_buffer_min_sched"] == 60
    assert pd.isna(valid["aux_prev_break_reason_sched"])
    overlap, mismatch = g.loc["t_overlap"], g.loc["t_mismatch"]
    assert overlap["aux_prev_break_reason_sched"] == "ground_too_short"
    assert overlap["aux_buffer_min_sched"] == -30          # leaves 30 min before the other lands
    assert mismatch["aux_prev_break_reason_sched"] == "airport_mismatch"
    assert pd.isna(mismatch["aux_buffer_min_sched"])       # another airport: no ground time
    inputs = gold.input_columns(out.columns)
    for row in (overlap, mismatch):
        assert row["x_prev_status"] == "broken link" and not row["x_has_prev"]
        assert pd.isna(row["x_buffer_min"])
        assert not [c for c in inputs if isinstance(row[c], str) and row[c] in PREV_REASONS]
    # the schema stops a build that would put the overlap's buffer back into the inputs
    leaked = out.copy()
    leaked.loc[leaked["id_flight_key"].eq("t_overlap"), "x_buffer_min"] = -30.0
    with pytest.raises(ValueError, match="aircraft-swap"):
        validate(gold_schema(MARGINS0), leaked, "leaked gold")


def test_chain_threshold_of_the_build(con):
    """build_gold --chain-hours: the threshold given to the build decides the links in the SQL
    (6 h on the ground: valid with 24 h, broken with 4 h) and the schema checks the rows
    against the threshold of THAT build."""
    rows = [{**leg("JFK", "ATL", "2025-07-15 08:00", 120), "tail": "six", "flight_key": "p_six"},
            {**leg("ATL", "MIA", "2025-07-15 16:00"), "tail": "six", "flight_key": "t_six"}]
    out_4, _ = run_gold(con, rows, "2025-07")
    out_24, _ = run_gold(con, rows, "2025-07", cfg={**CFG, "chain_break_ground_time_hours": 24})
    six_4 = out_4.set_index("id_flight_key").loc["t_six"]
    six_24 = out_24.set_index("id_flight_key").loc["t_six"]
    assert not six_4["x_has_prev"] and six_4["aux_prev_break_reason_sched"] == "ground_too_long"
    assert pd.isna(six_4["x_buffer_min"]) and six_4["x_chain_leg_number"] == 1
    assert six_24["x_has_prev"] and six_24["x_buffer_min"] == 360
    assert six_24["x_chain_leg_number"] == 2
    validate(gold_schema(MARGINS0, chain_hours=4), out_4, "4 h gold")
    validate(gold_schema(MARGINS0, chain_hours=24), out_24, "24 h gold")
    with pytest.raises(ValueError, match="chain threshold of this build"):
        validate(gold_schema(MARGINS0, chain_hours=4), out_24, "24 h rows, 4 h schema")


# ---- chain: SQL vs src ---------------------------------------------------------------------------

def test_chain_features_match_known_delay_at(con):
    rows = [
        leg("JFK", "ATL", "2025-07-15 08:00", 60, number=1, dep_delay=50.0, arr_delay=40.0),
        leg("ATL", "JFK", "2025-07-15 10:00", 60, number=2, dep_delay=20.0),   # in the air
        leg("JFK", "ATL", "2025-07-15 11:30", 60, number=3, cancelled=1),      # not left
        leg("ATL", "LAS", "2025-07-15 13:00", 60, number=4),                   # the flight
        leg("LAS", "ATL", "2025-07-15 19:00", 60, number=5),                   # new chain (5 h)
    ]
    out, _ = run_gold(con, rows, "2025-07")
    g = out.set_index("id_flight_key")
    me = g.loc[rows[3]["flight_key"]]
    t_pred = me["id_t_pred"]                                   # 11:00
    known = [known_delay_at(as_src(r), t_pred) for r in rows[:3]]   # (50 landed, 20, nothing)
    assert known[0] == (50.0, utc("2025-07-15 09:40")) and known[1][0] == 20.0
    assert known[2] == (None, None)                            # cancelled, not due at 11:00
    assert me["x_chain_leg_number"] == 4 and me["x_chain_hours"] == 5.0
    assert me["x_chain_max_known_delay"] == max(k[0] for k in known if k[0] is not None)
    assert me["ts_chain"] == max(k[1] for k in known if k[1] is not None)
    after_break = g.loc[rows[4]["flight_key"]]                # 5 h on the ground: new chain
    assert after_break["x_chain_leg_number"] == 1 and after_break["x_chain_hours"] == 0


# ---- traffic and network state ---------------------------------------------------------------

def test_traffic_counts_include_cancelled(con):
    rows = [leg("ATL", "MIA", "2025-07-15 15:20", number=1),
            leg("ATL", "BOS", "2025-07-15 15:05", number=2, cancelled=1),
            leg("ATL", "JFK", "2025-07-15 15:59", number=3, cancelled=1),
            leg("ATL", "LAS", "2025-07-15 14:10", number=4),
            leg("ATL", "MCI", "2025-07-15 16:50", number=5),
            leg("ATL", "MIA", "2025-07-15 17:10", number=6),     # 2 hours later: not counted
            leg("JFK", "MIA", "2025-07-15 15:30", 50, number=7, cancelled=1)]   # MIA 16:20
    flights = flights_table(rows)
    deps = flights[flights["flight_key"].eq(rows[0]["flight_key"])].assign(t_pred=pd.NaT)
    out = gold.traffic_features(con, flights, deps).iloc[0]
    assert out["origin_dep_1h"] == 3            # 15:20, 15:05 (cancelled), 15:59 (cancelled)
    assert out["origin_dep_3h"] == 5            # + 14:10 and 16:50
    assert out["dest_arr_1h"] == 2              # MIA 16:20 (ours) + JFK -> MIA 16:20 (cancelled)


NETWORK_ROWS = [
    leg("ATL", "MIA", "2025-07-15 15:30", number=1, dep_delay=10.0),   # left 15:40, on time
    leg("ATL", "MIA", "2025-07-15 15:30", number=2, dep_delay=40.0),   # left 16:10, late
    leg("ATL", "MIA", "2025-07-15 16:50", number=3, dep_delay=60.0),   # leaves 17:50: unknown
    leg("ATL", "MIA", "2025-07-15 16:30", number=4, dep_delay=60.0),   # not left, 30 min past
    leg("ATL", "MIA", "2025-07-15 16:00", number=5, cancelled=1),      # never leaves, 60 past
    leg("ATL", "MIA", "2025-07-15 17:10", number=6, dep_delay=120.0),  # after T_pred
    leg("ATL", "MIA", "2025-07-15 14:59", number=7, dep_delay=90.0),   # before the window
    leg("ATL", "MIA", "2025-07-15 15:00", number=8, dep_delay=0.0),    # window start: in
    leg("JFK", "MIA", "2025-07-15 16:00", number=9, dep_delay=90.0),   # other airport
    leg("ATL", "JFK", "2025-07-15 19:00", number=10),                  # the flight: T_pred 17:00
]


def test_network_state_ignores_future(con):
    """At T_pred 17:00, flight 3 (scheduled 16:50, leaves 17:50 with +60) is NOT known late:
    only 10 minutes have passed. Flight 4 (16:30, +60) is: 30 minutes have passed."""
    flights = flights_table(NETWORK_ROWS)
    me = flights.iloc[[9]].assign(t_pred=utc("2025-07-15 17:00"))
    out = gold.network_features(con, flights, me).iloc[0]
    assert out["net_n_flights"] == 6                       # flights 1, 2, 3, 4, 5, 8
    assert out["net_n_known_late"] == 3                    # flights 2, 4, 5
    assert out["net_late_share"] == 0.5
    # parity with the src rule, flight by flight
    in_window = [0, 1, 2, 3, 4, 7]
    expected = [known_late_at({"sched_dep_utc": NETWORK_ROWS[i]["sched_dep_utc"],
                               "DepDelay": NETWORK_ROWS[i]["y_DepDelay"],
                               "Cancelled": NETWORK_ROWS[i]["Cancelled"]},
                              utc("2025-07-15 17:00")) for i in in_window]
    assert sum(expected) == out["net_n_known_late"] and expected[2] is False


# ---- METAR: SQL vs src ------------------------------------------------------------------------

METAR_ROWS = [("ATL", "2025-07-15 15:52", 5.0, False, True),
              ("ATL", "2025-07-15 16:52", 7.0, False, True),
              ("ATL", "2025-07-15 16:57", NAN, False, False),     # could not be read
              ("ATL", "2025-07-15 17:52", 9.0, True, True),
              ("JFK", "2025-07-14 12:00", 3.0, False, True)]      # 29 h before: too old


@pytest.mark.parametrize("margin", [0, 3, 10])
def test_metar_sql_matches_last_metar_at_or_before(con, margin):
    metar = metar_table(METAR_ROWS)
    targets = pd.DataFrame({"flight_key": ["a", "b"], "side": ["o", "o"],
                            "station": ["ATL", "JFK"],
                            "t_pred": [utc("2025-07-15 17:00")] * 2,
                            "target": [utc("2025-07-15 19:00")] * 2})
    out = gold.metar_features(con, targets, metar, margin).set_index("flight_key")
    readable = metar[metar["parse_ok"] & metar["station"].eq("ATL")]
    ref = last_metar_at_or_before(readable, utc("2025-07-15 17:00"), margin)
    assert out.loc["a", "metar_valid"] == ref["valid"]
    assert out.loc["a", "metar_wind_kt"] == ref["wind_kt"]
    assert ref["valid"] == utc("2025-07-15 16:52" if margin <= 8 else "2025-07-15 15:52")
    # the failed 16:57 report was newer: skipped when the cut-off lets it in (margin 0 or 3)
    assert bool(out.loc["a", "metar_skipped_failed"]) == (margin <= 3)
    assert out.loc["b", "metar_status"] == "too_old" and pd.isna(out.loc["b", "metar_wind_kt"])


def test_fibi_metar_is_never_used(con):
    """A FIBI report ("filed but impracticable to transmit": not sent on time, real arrival time
    unknown) newer than a normal report is never chosen: the normal one is, as after an
    unreadable report. Only the WORD FIBI counts (not a longer word containing it)."""
    metar = metar_table([("ATL", "2025-07-15 15:52", 5.0, False, True),
                         ("ATL", "2025-07-15 16:52", 7.0, True, True),
                         ("JFK", "2025-07-15 16:51", 3.0, False, True)])
    metar["metar"] = pd.Series(["KATL 151552Z 27005KT 10SM SCT040 RMK AO2",
                                "KATL 151652Z 27007KT 10SM TSRA SCT040CB RMK AO2 FIBI",
                                "KJFK 151651Z 27003KT 10SM SCT050 RMK AO2 XFIBIX"], dtype="str")
    targets = pd.DataFrame({"flight_key": ["a", "b"], "side": ["o", "d"],
                            "station": ["ATL", "JFK"],
                            "t_pred": [utc("2025-07-15 17:00")] * 2,
                            "target": [utc("2025-07-15 19:00")] * 2})
    out = gold.metar_features(con, targets, metar, 0).set_index("flight_key")
    a = out.loc["a"]
    assert a["metar_valid"] == utc("2025-07-15 15:52") and a["metar_wind_kt"] == 5.0
    assert not a["metar_ts_weather"]                      # the FIBI thunderstorm is not seen
    assert a["metar_skipped_fibi"] and not a["metar_skipped_failed"]
    assert a["metar_extra_age_min"] == 60
    b = out.loc["b"]
    assert b["metar_valid"] == utc("2025-07-15 16:51") and not b["metar_skipped_fibi"]


# ---- TAF: SQL vs src ------------------------------------------------------------------------

R1 = "202507151120-KFFC-FTUS42-TAFATL"
A1 = "202507151335-KFFC-FTUS42-TAFATL-AAA"
C1 = "202507151335-KFFC-FTUS42-TAFATL-CCA"
TAF_GROUPS = [   # (product_id, ftype, fx_valid, fx_valid_end, raw)
    (R1, "Observation", "2025-07-15 11:20", None, "27008KT P6SM BKN035"),
    (R1, "Forecast", "2025-07-15 18:00", None, "FM151800 29012G22KT P6SM SCT040"),
    (R1, "Temporary", "2025-07-15 19:00", "2025-07-15 23:00", "1519/1523 3SM TSRA BKN030CB"),
    (R1, "Probability 30", "2025-07-16 02:00", "2025-07-16 06:00", "PROB30 1602/1606 2SM TSRA"),
    (A1, "Observation", "2025-07-15 13:35", None, "28010KT P6SM SCT040"),
    (C1, "Observation", "2025-07-15 13:35", None, "28011KT P6SM SCT045"),
    (C1, "Forecast", "2025-07-15 20:00", None, "FM152000 30014KT P6SM BKN055"),
]


def silver_taf(con) -> tuple[pd.DataFrame, dict]:
    """The hand-made TAF through the Silver steps -> (raw rows for src, Gold inputs)."""
    raw = pd.DataFrame(TAF_GROUPS, columns=["product_id", "ftype", "fx_valid", "fx_valid_end",
                                            "raw"])
    for col in ["fx_valid", "fx_valid_end"]:
        raw[col] = pd.to_datetime(raw[col], utc=True)
    raw["issued"] = pd.to_datetime(raw["product_id"].str[:12], format="%Y%m%d%H%M", utc=True)
    raw.insert(0, "station", "ATL")
    raw.insert(1, "icao", "KATL")
    raw.insert(2, "iem_station", "KATL")
    raw["file_row"] = range(len(raw))
    raw["is_base"] = raw["ftype"].isin(["Observation", "Forecast"])
    fixed = fix_periods(raw)
    products, groups = products_and_groups(con, fixed)
    groups = pd.concat([groups, parse_groups(groups)], axis=1)
    products = products[products["keep"]].assign(kind=lambda d: d["product_id"].map(taf_kind))
    taf = {"products": products[["station", "issued", "product_id", "kind"]],
           "groups": groups, "taf_stations": pd.DataFrame({"station": ["ATL"]})}
    return fixed.rename(columns={"issued": "valid"}), taf


TAF_TARGETS = [   # (T_pred, target)
    ("2025-07-15 12:00", "2025-07-15 14:00"),   # R1, first base group
    ("2025-07-15 12:00", "2025-07-15 19:30"),   # R1, FM 18:00 + TEMPO TSRA
    ("2025-07-15 13:35", "2025-07-15 20:00"),   # correction C1 (beats A1); FM 20:00 = new group
    ("2025-07-15 13:35", "2025-07-15 19:59"),   # C1, first group still
    ("2025-07-15 12:00", "2025-07-16 03:00"),   # R1, PROB30 TSRA at night
    ("2025-07-15 12:00", "2025-07-16 11:20"),   # issue + 24 h: not covered
    ("2025-07-15 11:00", "2025-07-15 13:00"),   # before any TAF
]


def test_taf_sql_matches_src(con):
    raw, taf = silver_taf(con)
    targets = pd.DataFrame({"flight_key": [f"f{i}" for i in range(len(TAF_TARGETS))],
                            "side": "o", "station": "ATL",
                            "t_pred": [utc(t) for t, _ in TAF_TARGETS],
                            "target": [utc(x) for _, x in TAF_TARGETS]})
    out = gold.taf_features(con, targets, **taf, margin_min=0).set_index("flight_key")
    for i, (t_pred, target) in enumerate(TAF_TARGETS):
        row = out.loc[f"f{i}"]
        latest = latest_taf_at_or_before(raw, utc(t_pred))
        in_force = (taf_groups_at(taf_groups_in_order(latest), utc(target))
                    if latest is not None else pd.DataFrame())
        assert bool(row["taf_covered"]) == (not in_force.empty), (t_pred, target)
        if in_force.empty:
            continue
        assert row["taf_product_id"] == latest["product_id"].iloc[0]
        assert bool(row["taf_ts"]) == in_force["raw"].str.contains("TS").any()
        base = in_force[in_force["is_base"]]["raw"].iloc[0]
        assert row["taf_wind_kt"] == float(re.search(r"\d{3}(\d{2})(G\d+)?KT", base).group(1))
    assert out.loc["f1", "taf_ts_temp_only"] and out.loc["f2", "taf_kind"] == "correction"
    assert out.loc["f4", "taf_ts_max_prob"] == 30
    assert out.loc["f5", "taf_status"] == "beyond_24h"
    assert out.loc["f6", "taf_status"] == "no_taf_issued_before"


# ---- radar: SQL vs src -----------------------------------------------------------------------

@pytest.mark.parametrize("t_pred, margin", [("2025-07-15 17:00", 0), ("2025-07-15 17:59", 0),
                                            ("2025-07-15 17:05", 10), ("2025-07-15 17:00", 65)])
def test_radar_frames_match_radar_frame_hours(con, t_pred, margin):
    targets = pd.DataFrame({"flight_key": ["f"], "side": ["o"], "station": ["ATL"],
                            "t_pred": [utc(t_pred)]})
    hours = pd.date_range("2025-07-15 12:00", "2025-07-15 18:00", freq="h", tz="UTC")
    radar = radar_table([("ATL", h, float(i)) for i, h in enumerate(hours)])
    frames = gold.radar_frames(con, targets, radar, margin, 3).sort_values("lag_h",
                                                                            ascending=False)
    assert frames["hour_utc"].tolist() == radar_frame_hours(utc(t_pred), 3, margin)
    summary = gold.radar_summary(con, gold.add_radar_status(frames, lambda s, h: "x"), 3).iloc[0]
    newest = frames.iloc[-1]
    assert summary["radar_share_ge40"] == newest["share_ge40"]
    assert summary["radar_trend_ge40"] == 2.0           # one more unit per hour, over 2 hours
    assert summary["radar_n_frames"] == 3 and summary["radar_status_lag0"] == "ok"


def test_absent_radar_frame_gets_its_reason(con):
    targets = pd.DataFrame({"flight_key": ["f"], "side": ["d"], "station": ["MIA"],
                            "t_pred": [utc("2025-07-15 17:00")]})
    radar = radar_table([("MIA", "2025-07-15 15:00", 1.0), ("MIA", "2025-07-15 16:00", 2.0)])
    frames = gold.add_radar_status(gold.radar_frames(con, targets, radar, 0, 3),
                                   lambda s, h: "image missing on server")
    summary = gold.radar_summary(con, frames, 3).iloc[0]
    assert summary["radar_status_lag0"] == "image missing on server"
    assert pd.isna(summary["radar_share_ge40"]) and pd.isna(summary["radar_trend_ge40"])
    assert summary["radar_n_frames"] == 2               # never a frame from after T_pred


# ---- radar publication check -------------------------------------------------------------------

def publication_case(con, newest_published: str):
    """ATL frames 15 / 16 / 17 UTC for T_pred 17:00 (margin 0); the 17:00 image (share 4 %)
    was written at newest_published. -> (frames, summary)."""
    targets = pd.DataFrame({"flight_key": ["f"], "side": ["o"], "station": ["ATL"],
                            "t_pred": [utc("2025-07-15 17:00")]})
    radar = radar_table([("ATL", "2025-07-15 15:00", 1.0, "2025-07-15 14:58:59"),
                         ("ATL", "2025-07-15 16:00", 2.0, "2025-07-15 15:58:59"),
                         ("ATL", "2025-07-15 17:00", 4.0, newest_published)])
    frames = gold.add_radar_status(gold.radar_frames(con, targets, radar, 0, 3),
                                   lambda s, h: "not in file")
    return frames, gold.radar_summary(con, frames, 3).iloc[0]


def test_radar_frame_published_after_t_pred_is_never_used(con):
    """The 17:00 image was regenerated the next day (as after an IEM outage): it did not exist
    at T_pred, so it counts exactly like a missing frame."""
    for late in ["2025-07-16 13:18:59", "2025-07-15 17:00:59"]:
        _frames, summary = publication_case(con, late)
        assert summary["radar_status_lag0"] == "published after T_pred", late
        assert pd.isna(summary["radar_share_ge40"]) and pd.isna(summary["radar_max_dbz_near"])
        assert pd.isna(summary["radar_trend_ge40"]) and summary["radar_n_frames"] == 2
        assert summary["ts_radar"] == utc("2025-07-15 15:58:59")    # newest USABLE frame (16:00)


def test_radar_frame_published_before_t_pred_is_used(con):
    for written in ["2025-07-15 16:58:59", "2025-07-15 17:00:00"]:     # <= T_pred - margin
        _frames, summary = publication_case(con, written)
        assert summary["radar_status_lag0"] == "ok" and summary["radar_share_ge40"] == 4.0
        assert summary["radar_trend_ge40"] == 3.0 and summary["radar_n_frames"] == 3
        assert summary["ts_radar"] == utc(written)       # its publication time, not 17:00


def test_gold_ts_radar_is_the_publication_time(con):
    rows = [leg("ATL", "MIA", "2025-07-15 19:00", 60)]                   # T_pred 17:00
    radar_rows = [(s, f"2025-07-15 {h}:00", 1.0, f"2025-07-15 {h - 1}:58:59")
                  for s in ["ATL", "MIA"] for h in (15, 16, 17)]
    radar_rows[2] = ("ATL", "2025-07-15 17:00", 1.0, "2025-07-16 13:18:59")   # origin newest late
    out, frames = run_gold(con, rows, "2025-07", radar_rows=radar_rows)
    me = out.iloc[0]
    assert me["aux_o_radar_status_lag0"] == "published after T_pred"
    assert me["x_o_radar_n_frames"] == 2 and pd.isna(me["x_o_radar_share_ge40"])
    assert me["ts_o_radar"] == utc("2025-07-15 15:58:59")
    assert me["aux_d_radar_status_lag0"] == "ok" and me["x_d_radar_n_frames"] == 3
    assert me["ts_d_radar"] == utc("2025-07-15 16:58:59")
    validate(gold_schema(MARGINS0), out, "hand-made gold")
    checks = radar_publication_checks(out, frames)
    assert checks["radar_published_late_flights"] == checks["o_radar_published_late_newest"] == 1
    assert checks["d_radar_published_late_any"] == 0
    assert checks["radar_used_frames_without_published"] == 0


# ---- labels, embargo, keys, inputs -----------------------------------------------------------

def test_split_embargo_next_label(con):
    """A training row whose next leg is in the validation period loses its propagation label
    (it would come from the next period); inside one period the label is kept."""
    rows = [leg("ATL", "JFK", "2025-12-31 21:00", 120, tail="N1", number=1),
            leg("JFK", "BOS", "2026-01-01 00:30", 60, tail="N1", number=2, dep_delay=33.0,
                split="validation"),
            leg("ATL", "JFK", "2025-12-30 12:00", 120, tail="N2", number=3),
            leg("JFK", "BOS", "2025-12-30 15:00", 60, tail="N2", number=4, dep_delay=33.0)]
    out, _ = run_gold(con, rows, "2025-12")
    g = out.set_index("id_flight_key")
    across = g.loc[rows[0]["flight_key"]]
    assert not across["next_label_ok"] and across["aux_next_label_issue"] == "split_embargo"
    assert pd.isna(across["y_next_dep_delay"])
    inside = g.loc[rows[2]["flight_key"]]
    assert inside["next_label_ok"] and inside["y_next_dep_delay"] == 33.0


def test_no_duplicate_flights_and_cancelled_rows_kept(con):
    rows = [leg("ATL", "JFK", "2025-07-15 12:00", number=1),
            leg("ATL", "JFK", "2025-07-15 12:00", number=1, tail="N2", cancelled=1)
            | {"Dest": "MIA", "DestAirportID": AIRPORT_ID["MIA"],
               "flight_key": "2025-07-15|DL|1|ATL|MIA|1200"},       # same old key, other Dest
            leg("ATL", "BOS", "2025-07-15 13:00", number=2, diverted=1),
            leg("MIA", "ATL", "2025-07-15 09:00", number=3),          # not a hub departure
            leg("ATL", "JFK", "2025-08-01 12:00", number=4)]          # next month
    out, _ = run_gold(con, rows, "2025-07")
    assert out["id_flight_key"].is_unique and len(out) == 3
    labels = out.set_index("id_flight_key")["label_ok"]
    assert labels.tolist() == [True, False, False]                     # cancelled, diverted kept
    validate(gold_schema(MARGINS0), out, "hand-made gold")


def test_only_x_columns_are_inputs():
    names = [name for name, _kind, _rule in GOLD_COLUMNS]
    assert all(n.startswith(GOLD_PREFIXES) or n in LABEL_FILTERS for n in names)
    inputs = gold.input_columns(names)
    assert inputs == [n for n in names if n.startswith("x_")]
    # the flight's own after-the-flight values and the cause columns are never inputs
    forbidden = {"x_dep_delay", "x_arr_delay", "x_dep_time", "x_arr_time", "x_taxi_out",
                 "x_wheels_off", "x_cancelled", "x_diverted", "x_cancellation_code",
                 "x_late_aircraft_delay", "x_weather_delay", "x_nas_delay", "x_carrier_delay",
                 "x_security_delay", "x_flight_key", "x_t_pred"}
    assert not forbidden & set(inputs)
    assert not any(c.lower().replace("aux_", "x_") in inputs for c in AUX_COLS)
    assert not [n for n in inputs if "storm_day" in n or "event" in n or "label" in n]
    # aircraft-swap details: the break reason of the previous-leg link is analysis only
    assert not [n for n in inputs if "break_reason" in n]
    assert {"aux_prev_break_reason_sched", "aux_buffer_min_sched"} <= set(names)


def test_all_features_before_prediction_time(con):
    """Every ts_ <= T_pred - margin of its source, also with margins > 0; a ts_ moved after
    T_pred is caught by the schema check."""
    rows = [leg("JFK", "ATL", "2025-07-15 15:00", 60, dep_delay=20.0),
            leg("ATL", "MIA", "2025-07-15 18:30", 60, number=2)]          # T_pred 16:30
    metar_rows = [("ATL", "2025-07-15 16:25", 5.0, False, True),
                  ("ATL", "2025-07-15 16:30", 6.0, False, True),
                  ("MIA", "2025-07-15 15:53", 4.0, False, True)]
    radar_rows = [(s, f"2025-07-15 {h}:00", 1.0) for s in ["ATL", "MIA"] for h in (13, 14, 15, 16)]
    for margins in [MARGINS0, {"metar": 3, "taf": 10, "radar": 40}]:
        cfg = {**CFG, "availability_margin_minutes": margins}
        out, _ = run_gold(con, rows, "2025-07", metar_rows, radar_rows=radar_rows, cfg=cfg)
        validate(gold_schema(margins), out, "hand-made gold")
        assert ts_before_t_pred(out, margins).all()
        me = out[out["id_flight_key"].eq(rows[1]["flight_key"])].iloc[0]
        expected_metar = "16:30" if margins["metar"] == 0 else "16:25"
        assert me["ts_o_metar"] == utc(f"2025-07-15 {expected_metar}")
        expected_radar = "16:00" if margins["radar"] == 0 else "15:00"
        assert me["ts_o_radar"] == utc(f"2025-07-15 {expected_radar}")
    leaked = out.copy()
    leaked.loc[leaked.index[-1], "ts_o_metar"] = leaked["id_t_pred"].iloc[-1] + pd.Timedelta(
        minutes=1)
    assert not ts_before_t_pred(leaked, MARGINS0).all()
    with pytest.raises(ValueError, match="leakage"):
        validate(gold_schema(MARGINS0), leaked, "leaked gold")


# ---- calendar and events ---------------------------------------------------------------------

def test_days_to_holiday_signed_and_clipped():
    days = pd.Series(pd.to_datetime(["2025-11-25", "2025-11-27", "2025-11-30", "2025-12-28",
                                     "2025-12-29", "2026-01-03", "2026-07-03", "2025-08-15"]))
    out = days_to_holiday(days, major_holidays(range(2024, 2028)))
    # Thanksgiving 2025-11-27: -2, 0, +3; Dec 28 = Christmas +3, Dec 29 = New Year -3;
    # Jan 3 = New Year +2; July 3 2026 = -1 (the observed day off is not used); mid-August = -7
    assert out.tolist() == [-2, 0, 3, 3, -3, 2, -1, -7]


def test_event_days_are_flagged_and_must_not_overlap(con):
    cfg = {**CFG, "event_days": [{"name": "outage", "first_day": "2025-07-15",
                                  "last_day": "2025-07-16"}]}
    out, _ = run_gold(con, [leg("ATL", "JFK", "2025-07-15 12:00")], "2025-07", cfg=cfg)
    assert out["aux_event_day"].tolist() == ["outage"]
    with pytest.raises(ValueError, match="overlap"):
        gold.events_table({"event_days": [
            {"name": "a", "first_day": "2025-07-01", "last_day": "2025-07-05"},
            {"name": "b", "first_day": "2025-07-05", "last_day": "2025-07-06"}]})


# ---- real data (skipped when data_dir or the Gold files are missing, e.g. in CI) -----------

def _gold_file(month: str):
    from src.ingest.utils import load_config
    cfg = load_config()
    path = Path(cfg["data_dir"]) / "gold" / f"gold_{month.replace('-', '_')}.parquet"
    return cfg, path


def _gold_log(month: str) -> dict | None:
    from src.ingest.utils import load_config
    path = (Path(load_config()["data_dir"]) / "gold" / "_logs"
            / f"gold_{month.replace('-', '_')}.json")
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


# METAR of WN 418 (T_pred 2025-07-01 17:00) = last readable report <= 17:00 - margin.metar
WN418_METAR = {0: ("16:52", "16:53"),     # notebook 03's saved run
               10: ("15:52", "16:00")}    # MCI 16:00 is a special report


@pytest.mark.data
def test_wn418_row_matches_notebook_03():
    """The WN 418 ATL -> MCI row of notebook 03, for the margins the Gold file was built with
    ("margins" in gold/_logs/gold_2025_07.json)."""
    _cfg, path = _gold_file("2025-07")
    log = _gold_log("2025-07")
    if not path.exists() or log is None:
        pytest.skip("gold_2025_07.parquet or its log not built")
    margins = log["margins"]
    if margins["metar"] not in WN418_METAR:
        pytest.skip(f"gold_2025_07 was built with METAR margin {margins['metar']} min; the "
                    f"expected WN 418 METAR times are known only for margins "
                    f"{sorted(WN418_METAR)}")
    g = pd.read_parquet(path)
    atl = g[g["id_origin"].eq("ATL") & g["id_date"].eq("2025-07-01")]
    assert len(atl) == 841 and int((atl["aux_cancelled"].eq(0)
                                    & atl["aux_diverted"].eq(0)).sum()) == 791
    r = atl[atl["id_airline"].eq("WN") & atl["id_flight_number"].eq(418)].iloc[0]
    assert (r["id_dest"], r["id_tail"]) == ("MCI", "N8617E")
    assert r["id_t_pred"] == utc("2025-07-01 17:00")
    assert r["id_prev_flight_key"].startswith("2025-07-01|WN|974|HOU|ATL")
    assert r["x_prev_status"] == "in the air" and r["x_prev_dep_delay"] == 4
    assert pd.isna(r["x_prev_arr_delay"])
    # valid link, 40 min on the ground (HOU -> ATL lands 18:20, WN 418 leaves 19:00 UTC)
    assert r["x_buffer_min"] == r["aux_buffer_min_sched"] == 40
    assert pd.isna(r["aux_prev_break_reason_sched"])
    o_metar, d_metar = WN418_METAR[margins["metar"]]
    assert r["ts_o_metar"] == utc(f"2025-07-01 {o_metar}")
    assert r["ts_d_metar"] == utc(f"2025-07-01 {d_metar}")
    unchecked = []
    if margins["taf"] <= 52:           # AAC issued 16:08 = 52 min before T_pred
        assert r["ts_o_taf"] == utc("2025-07-01 16:08") and r["x_o_taf_kind"] == "amendment"
        assert r["aux_o_taf_product_id"].endswith("-AAC") and r["x_o_taf_ts"]
        assert r["ts_d_taf"] == utc("2025-07-01 11:25")
    else:
        unchecked.append(f"TAF (margin {margins['taf']} > 52 min)")
    if margins["radar"] == 0:
        assert [r[f"id_o_crop_key_lag{k}"] for k in (2, 1, 0)] == \
            ["ATL_2025070115", "ATL_2025070116", "ATL_2025070117"]
        assert r["x_o_radar_share_ge40"] == pytest.approx(0.38, abs=0.005)
        assert r["x_o_radar_trend_ge40"] == pytest.approx(0.38, abs=0.005)    # 0 % -> 0.38 %
        assert r["ts_o_radar"] == utc("2025-07-01 16:58:59")   # the 17:00 image was written then
    else:
        unchecked.append(f"radar (margin {margins['radar']} != 0)")
    assert r["y_dep_delay"] == 89 and r["y_next_dep_delay"] == 149
    assert r["aux_next_flight_key"].startswith("2025-07-01|WN|2790|MCI|LAS")
    if unchecked:
        pytest.skip("WN 418 checked except: " + ", ".join(unchecked))


@pytest.mark.data
def test_gold_logs_use_the_config_margins():
    from src.ingest.utils import load_config
    cfg = load_config()
    logs = sorted((Path(cfg["data_dir"]) / "gold" / "_logs").glob("gold_????_??.json"))
    if not logs:
        pytest.skip("no Gold log")
    expected = cfg["availability_margin_minutes"]
    wrong = {p.stem: m for p in logs
             if (m := json.loads(p.read_text(encoding="utf-8")).get("margins")) != expected}
    assert not wrong, (f"Gold months built with other margins than config.yaml {expected}: "
                       f"{wrong} (rebuild them with build_gold --force)")


@pytest.mark.data
def test_no_used_radar_frame_published_after_t_pred():
    """Every frame used by Gold (status ok) was written on IEM at or before T_pred - margin."""
    from src.ingest.utils import load_config
    from src.transform.load import read_radar_publish_times
    cfg = load_config()
    files = sorted((Path(cfg["data_dir"]) / "gold").glob("gold_????_??.parquet"))
    publish = read_radar_publish_times(cfg)
    if not files or publish.empty:
        pytest.skip("no Gold file or no raw/radar_publish_times.parquet")
    published = pd.Series(publish["published_utc"].to_numpy(),
                          index=publish["stamp_utc"].dt.strftime("%Y%m%d%H"))
    margin = pd.Timedelta(minutes=cfg["availability_margin_minutes"]["radar"])
    checked = 0
    for path in files:
        cols = ["id_t_pred"] + [f"{p}_{s}_{c}{k}" for s in "od" for k in range(3)
                                for p, c in [("id", "crop_key_lag"), ("aux", "radar_status_lag")]]
        g = pd.read_parquet(path, columns=cols)
        for s in "od":
            for k in range(3):
                used = g[f"aux_{s}_radar_status_lag{k}"].eq("ok")
                pub = g.loc[used, f"id_{s}_crop_key_lag{k}"].str[-10:].map(published)
                late = pub.notna() & (pub > g.loc[used, "id_t_pred"] - margin)
                assert not late.any(), (f"{path.name} {s} lag {k}: {int(late.sum())} frames used "
                                        "although written after T_pred - margin")
                checked += int(pub.notna().sum())
    assert checked > 0


@pytest.mark.data
def test_buffer_min_empty_on_broken_links():
    """Every label_ok row of every Gold month: x_buffer_min is NULL whenever x_has_prev is False
    (the buffer of a broken link is an aircraft-swap detail, aux_ only) and equals the
    scheduled ground time (aux_buffer_min_sched) on a valid link."""
    from src.ingest.utils import load_config
    files = sorted((Path(load_config()["data_dir"]) / "gold").glob("gold_????_??.parquet"))
    if not files:
        pytest.skip("no Gold file")
    cols = ["label_ok", "x_has_prev", "x_buffer_min", "aux_buffer_min_sched"]
    broken_rows = 0
    for path in files:
        g = pd.read_parquet(path, columns=cols)
        g = g[g["label_ok"]]
        broken = ~g["x_has_prev"]
        assert g.loc[broken, "x_buffer_min"].isna().all(), path.name
        valid = g[~broken]
        assert valid["x_buffer_min"].eq(valid["aux_buffer_min_sched"]).all(), path.name
        broken_rows += int(broken.sum())
    assert broken_rows > 0


@pytest.mark.data
def test_ok_crop_keys_exist_in_their_npz():
    from src.transform.load import _crop_path, _npz_keys
    cfg, path = _gold_file("2025-07")
    if not path.exists():
        pytest.skip("gold_2025_07.parquet not built")
    g = pd.read_parquet(path)
    keys = set()
    for side in "od":
        for lag in (0, 1, 2):
            ok = g[f"aux_{side}_radar_status_lag{lag}"].eq("ok")
            keys |= set(g.loc[ok, f"id_{side}_crop_key_lag{lag}"])
    assert keys
    for key in keys:
        hour = pd.to_datetime(key.rsplit("_", 1)[1], format="%Y%m%d%H", utc=True)
        assert key in _npz_keys(str(_crop_path(hour, cfg))), key


@pytest.mark.data
def test_july_2025_reference_numbers():
    _cfg, path = _gold_file("2025-07")
    if not path.exists():
        pytest.skip("gold_2025_07.parquet not built")
    g = pd.read_parquet(path)
    flown = g[g["aux_cancelled"].eq(0) & g["aux_diverted"].eq(0)]
    assert len(flown) == 202_956
    assert round(100 * flown["aux_prev_link_valid_full"].mean(), 2) == 75.15
    share = (100 * flown["aux_prev_status_full"].value_counts(normalize=True)).round(2)
    assert share.to_dict() == {"in the air": 63.31, "broken link": 24.82,
                               "late, still on the ground": 5.06, "arrived": 4.93,
                               "not due yet": 1.85, "no previous leg": 0.03}
    buffer = flown.loc[flown["aux_prev_link_valid_full"], "x_buffer_min"]
    assert buffer.quantile([0.1, 0.5, 0.9]).tolist() == [42, 64, 105]
