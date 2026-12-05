"""Tests of the Silver layer: the SQL files of sql/silver/ and the new pure functions.

Hand-made inputs only (no data_dir file is read), so CI can run them. The SQL runs in an
in-memory DuckDB connection, exactly as in the build. Where SQL re-implements a src function
(TAF group periods, TAF product tie rule), a parity test compares the two.
"""
import math

import numpy as np
import pandas as pd
import pytest

from src.transform.crop_radar import NO_ECHO_DBZ, crop_features
from src.transform.parse_taf import (
    latest_taf_at_or_before,
    parse_taf_group,
    rebuild_group_end,
    taf_groups_in_order,
)
from src.transform.schemas import FLIGHTS, validate
from src.transform.silver_airports import build_airports
from src.transform.silver_flights import (
    add_utc_columns,
    finalize,
    number_as_integer,
    splits_table,
    zones_by_airport_id,
)
from src.transform.silver_io import connect, months_between
from src.transform.silver_metar import flag_and_dedupe
from src.transform.silver_radar import attach_published
from src.transform.silver_taf import fix_periods, products_and_groups

NAN = float("nan")


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


@pytest.fixture
def con():
    return connect()


# ---- DuckDB connection ------------------------------------------------------------------

def test_connection_works_in_utc(con):
    """The PC's zone (Africa/Tunis) must never leak in: 23:52 UTC stays hour 23 (Tunis: 00)."""
    df = pd.DataFrame({"t": [utc("2025-07-15 23:52")]})
    con.register("d", df)
    assert con.execute("SELECT hour(t), minute(t) FROM d").fetchone() == (23, 52)
    assert con.execute("SELECT t FROM d").df()["t"].iloc[0] == utc("2025-07-15 23:52")


def test_months_between():
    assert months_between("2025-11", "2026-02") == ["2025-11", "2025-12", "2026-01", "2026-02"]


# ---- airports ---------------------------------------------------------------------------

def hand_airports(con) -> pd.DataFrame:
    """Palm Beach seen as PBI (until July 2026) then DJT (same AirportID 14027), plus ATL."""
    codes = pd.DataFrame({
        "airport_id": [14027, 14027, 10397],
        "code": ["PBI", "DJT", "ATL"],
        "first_date": pd.to_datetime(["2024-01-01", "2026-08-01", "2024-01-01"]),
        "last_date": pd.to_datetime(["2026-07-31", "2026-08-31", "2026-08-31"]),
        "n_rows": [100, 10, 1000],
    })
    ap_data = pd.DataFrame({"code": ["PBI", "ATL"],                 # airportsdata: no DJT
                            "tz": ["America/New_York", "America/New_York"]})
    stations = pd.DataFrame({"iata": ["PBI", "ATL"], "icao": ["KPBI", "KATL"],
                             "lat": [26.68, 33.64], "lon": [-80.10, -84.43]})
    return build_airports(con, codes, ap_data, stations, {"DJT": "PBI"}, ["ATL"])


def test_alias_djt_gets_the_pbi_zone(con):
    airports = hand_airports(con).set_index("airport_id")
    pbi = airports.loc[14027]
    assert pbi["codes"] == "DJT,PBI" and pbi["code_latest"] == "DJT"
    assert pbi["airportsdata_code"] == "PBI" and pbi["tz"] == "America/New_York"
    assert pbi["station"] == "PBI" and pbi["has_weather_station"] and not pbi["is_hub"]
    assert airports.loc[10397, "is_hub"]
    # A flight leaving "DJT" finds its zone through the AirportID.
    assert zones_by_airport_id(airports.reset_index())["14027"] == "America/New_York"


# ---- flights ----------------------------------------------------------------------------

AIRPORTS = pd.DataFrame({
    "airport_id": [10397, 12478, 11193, 12889, 14027],     # ATL, JFK, CVG, LAS, PBI/DJT
    "tz": ["America/New_York", "America/New_York", "America/New_York",
           "America/Los_Angeles", "America/New_York"],
    "is_hub": [True, True, False, True, False],
})
CFG = {"split": {"train": ["2024-01-01", "2025-12-31"], "validation": ["2026-01-01",
                 "2026-02-28"], "test": ["2026-03-01", "2026-10-27"]}}
CODE_OF = {10397: "ATL", 12478: "JFK", 11193: "CVG", 12889: "LAS", 14027: "DJT", 99999: "XXX"}


def bts_row(**changes) -> dict:
    """One BTS row: DL 1 ATL 14:30 EDT (18:30 UTC) -> JFK, 135 min, arrives 16:45 EDT."""
    row = {
        "FlightDate": pd.Timestamp("2025-07-15"), "Reporting_Airline": "DL",
        "Flight_Number_Reporting_Airline": 1, "Tail_Number": "N123DL",
        "Origin": "ATL", "Dest": "JFK", "OriginAirportID": 10397, "DestAirportID": 12478,
        "CRSDepTime": "1430", "DepTime": "1435", "CRSArrTime": "1645", "ArrTime": "1650",
        "CRSElapsedTime": 135.0, "DepDelay": 5.0, "DepDel15": 0.0, "ArrDelay": 5.0,
        "ArrDel15": 0.0, "Cancelled": 0.0, "Diverted": 0.0, "CarrierDelay": NAN,
        "WeatherDelay": NAN, "NASDelay": NAN, "SecurityDelay": NAN, "LateAircraftDelay": NAN,
        "Distance": 760.0, "CancellationCode": None, "TaxiOut": 15.0, "WheelsOff": "1450",
    }
    row.update(changes)
    row["Origin"] = CODE_OF[row["OriginAirportID"]]
    row["Dest"] = CODE_OF[row["DestAirportID"]]
    return row


def silver_flights(con, rows: list[dict]) -> pd.DataFrame:
    """Hand-made BTS rows -> Silver rows, with the same two steps as the build."""
    raw = pd.DataFrame(rows)
    raw["src_row"] = np.arange(len(raw))
    raw = number_as_integer(raw)
    bts_utc = add_utc_columns(raw, zones_by_airport_id(AIRPORTS))
    return finalize(con, bts_utc, AIRPORTS, splits_table(CFG))


def test_normal_flight_passes_the_schema(con):
    out = silver_flights(con, [bts_row()])
    validate(FLIGHTS, out, "hand-made flight")
    row = out.iloc[0]
    assert row["sched_dep_utc"] == utc("2025-07-15 18:30")
    assert row["sched_arr_utc"] == utc("2025-07-15 20:45")
    assert row["time_quality"] == "ok" and row["sched_inconsistent"] == "ok"
    assert row["is_hub_departure"] and row["split"] == "train"
    assert row["flight_key"] == "2025-07-15|DL|1|ATL|JFK|1430"


def test_labels_and_analysis_columns_are_prefixed(con):
    out = silver_flights(con, [bts_row()])
    for col in ["DepDelay", "DepDel15", "ArrDelay", "DepTime", "ArrTime", "TaxiOut",
                "WheelsOff", "LateAircraftDelay", "WeatherDelay", "CancellationCode"]:
        assert col not in out.columns
    assert {"y_DepDelay", "y_DepDel15", "aux_ArrDelay", "aux_LateAircraftDelay",
            "aux_CancellationCode", "aux_WheelsOff"} <= set(out.columns)


@pytest.mark.parametrize("raw_tail, tail", [
    ("N123DL", "N123DL"), ("n346FR", "N346FR"), ("N360Fr", "N360FR"), ("  N1AB ", "N1AB"),
    ("", None), ("   ", None), (None, None),
])
def test_tail_normalisation(con, raw_tail, tail):
    row = silver_flights(con, [bts_row(Tail_Number=raw_tail)]).iloc[0]
    assert (row["tail"] if pd.notna(row["tail"]) else None) == tail
    assert (row["tail_raw"] if pd.notna(row["tail_raw"]) else None) == raw_tail


def test_flight_key_unique_for_two_jfk_departures(con):
    """2026-01-04 F9 3237 left JFK twice (to CVG and to LAS): same old key, different keys."""
    common = {"FlightDate": pd.Timestamp("2026-01-04"), "Reporting_Airline": "F9",
              "Flight_Number_Reporting_Airline": 3237, "OriginAirportID": 12478,
              "Cancelled": 1.0, "DepDelay": NAN, "DepDel15": NAN}
    out = silver_flights(con, [bts_row(**common, DestAirportID=11193, CRSDepTime="0600"),
                               bts_row(**common, DestAirportID=12889, CRSDepTime="0700")])
    old_key = ["FlightDate", "Reporting_Airline", "Flight_Number_Reporting_Airline", "Origin"]
    assert out.duplicated(old_key).sum() == 1            # the old key collides...
    assert out["flight_key"].is_unique                   # ...the new one does not
    assert out["split"].eq("validation").all()


def test_missing_flight_number_is_kept(con):
    """2024-08-25 F9 MIA -> ATL has no flight number: kept, key part empty, integer type kept."""
    raw = [bts_row(Flight_Number_Reporting_Airline=NAN, CRSDepTime="0600"),
           bts_row(Flight_Number_Reporting_Airline=1080.0, CRSDepTime="0900")]
    out = silver_flights(con, raw)
    assert out["flight_key"].tolist() == ["2025-07-15|DL||ATL|JFK|0600",
                                          "2025-07-15|DL|1080|ATL|JFK|0900"]   # not '1080.0'
    assert str(out["Flight_Number_Reporting_Airline"].dtype) == "Int64"
    validate(FLIGHTS, out, "flight without number")


def test_time_quality_precedence(con):
    """When several problems apply, the most serious one is shown."""
    rows = [
        bts_row(CRSDepTime="2500", CRSElapsedTime=-5.0),           # invalid + bad duration
        bts_row(OriginAirportID=99999, CRSElapsedTime=-5.0),       # no zone + bad duration
        bts_row(FlightDate=pd.Timestamp("2025-11-02"), OriginAirportID=12889,
                CRSDepTime="0130", CRSElapsedTime=0.0),            # DST ambiguous + bad duration
        bts_row(CRSElapsedTime=NAN),                               # bad duration only
        bts_row(CRSArrTime="1700"),                                # arrival disagrees
        bts_row(CRSArrTime="16:45"),                               # arrival text invalid
        bts_row(),                                                 # no problem
    ]
    for number, row in enumerate(rows, start=1):     # one flight number each: unique keys
        row["Flight_Number_Reporting_Airline"] = number
    out = silver_flights(con, rows)
    assert out["time_quality"].tolist() == [
        "invalid", "no_time_zone", "dst_ambiguous", "invalid_duration", "sched_inconsistent",
        "sched_not_checkable", "ok"]
    assert out["dep_time_issue"].tolist()[:4] == ["invalid", "no_time_zone", "dst_ambiguous",
                                                  "ok"]
    validate(FLIGHTS, out, "hand-made flights")          # flags and NaT agree with the schema


def test_sched_inconsistent_has_three_states(con):
    out = silver_flights(con, [
        bts_row(),                                    # arrival 16:45 matches -> ok
        bts_row(CRSArrTime="1845"),                   # 2 h off -> inconsistent
        bts_row(CRSElapsedTime=NAN),                  # no arrival at all -> not_checkable
        bts_row(CRSArrTime=None),                     # nothing to compare -> not_checkable
    ])
    assert out["sched_inconsistent"].tolist() == ["ok", "inconsistent", "not_checkable",
                                                  "not_checkable"]


def test_overnight_arrival_on_next_date_is_consistent(con):
    """ATL 23:00 + 150 min = 01:30 next day at JFK: CRSArrTime 0130 is consistent."""
    row = silver_flights(con, [bts_row(CRSDepTime="2300", CRSElapsedTime=150.0,
                                       CRSArrTime="0130")]).iloc[0]
    assert row["sched_inconsistent"] == "ok"
    assert row["sched_arr_utc"] == utc("2025-07-16 05:30")


# ---- METAR ------------------------------------------------------------------------------

def metar_rows(rows: list[tuple]) -> pd.DataFrame:
    """(UTC time, text) -> the raw METAR table of station ATL, in file order."""
    return pd.DataFrame({"station": "ATL", "iem_id": "ATL",
                         "valid": [utc(t) for t, _ in rows], "metar": [m for _, m in rows],
                         "file_row": range(len(rows))})


FULL = "KATL 151552Z 27008KT 10SM FEW040 32/21 A3001 RMK AO2 SLP160 T03220211"
MADISHF = "KATL 151552Z AUTO 27008KT 10SM FEW040 32/21 A3001 RMK T03220211 LONG TAIL MADISHF"


def test_metar_dedupe_order(con):
    out = flag_and_dedupe(con, metar_rows([
        ("2025-07-15 15:52", MADISHF),         # longer than the full report, still loses
        ("2025-07-15 15:52", FULL),
        ("2025-07-15 16:52", "KATL 151652Z 28010KT 10SM FEW045 33/21 A3000 RMK AO2 X"),
        ("2025-07-15 16:52", "KATL 151652Z COR 28010KT 10SM FEW045 33/21 A3000"),  # COR wins
        ("2025-07-15 17:52", "KATL 151752Z 29010KT 10SM FEW050 33/20 A2999"),
        ("2025-07-15 17:52", "KATL 151752Z 29010KT 10SM FEW050 33/20 A2999 RMK AO2"),
        ("2025-07-15 18:52", MADISHF.replace("1552", "1852")),    # alone: kept
    ]))
    kept = out[out["keep"]].set_index("valid")["metar"]
    assert kept[utc("2025-07-15 15:52")] == FULL
    assert "COR" in kept[utc("2025-07-15 16:52")]
    assert kept[utc("2025-07-15 17:52")].endswith("RMK AO2")
    assert "MADISHF" in kept[utc("2025-07-15 18:52")]
    assert out.loc[~out["keep"], "drop_reason"].tolist() == ["madishf_copy", "cor_preferred",
                                                              "shorter_text"]
    assert out.groupby("valid")["keep"].sum().eq(1).all()      # exactly one row per time


def test_metar_flags(con):
    out = flag_and_dedupe(con, metar_rows([
        ("2025-07-15 14:52", FULL), ("2025-07-15 15:52", FULL + " $"),
        ("2025-07-15 16:20", "KATL 151620Z 27008KT 3SM TSRA BKN030CB 30/22 A3001"),
        ("2025-07-15 16:52", "KATL 151652Z COR 28010KT 10SM FEW045 33/21 A3000"),
        ("2025-07-15 17:52", "KBLV 151752Z 31007KT 10SM CLR 09/07 A3004 RMK AO2A $ COR 1757"),
    ])).set_index("valid")
    assert out["routine_minute"].eq(52).all()                     # most frequent minute
    assert out["is_special"].tolist() == [False, False, True, False, False]
    assert out["maintenance"].tolist() == [False, True, False, False, True]
    assert out["is_cor"].tolist() == [False, False, False, True, True]


# ---- TAF: periods rebuilt from the raw text ------------------------------------------------

@pytest.mark.parametrize("raw, start, end", [
    ("PROB30 3020/3024 4SM -TSRA BR", "2024-06-30 20:00", "2024-07-01 00:00"),  # 30-day month
    ("PROB30 3120/3124 4SM TSRA", "2024-07-31 20:00", "2024-08-01 00:00"),     # 31-day month
    ("TEMPO 3121/0103 2SM TSRA", "2024-01-31 21:00", "2024-02-01 03:00"),      # month change
    ("0123/0203 3SM -RA", "2024-03-01 23:00", "2024-03-02 03:00"),             # normal case
    ("PROB30 3122/0104 1SM SN", "2024-12-31 22:00", "2025-01-01 04:00"),       # year change
])
def test_rebuild_group_end(raw, start, end):
    assert rebuild_group_end(raw, utc(start)) == utc(end)


@pytest.mark.parametrize("raw, start", [
    ("PROB30 3020/3024 4SM", "2024-06-29 20:00"),      # text start differs from fx_valid
    ("4SM -RA BR OVC015", "2024-06-30 20:00"),         # no period in the text
    ("TEMPO 0100/0212 2SM", "2024-03-01 00:00"),       # 36 h: longer than any TAF
    ("TEMPO 3018/3024 2SM", "2024-02-29 18:00"),       # day 30 does not exist in February
    (None, "2024-06-30 20:00"),
])
def test_rebuild_group_end_refuses_to_guess(raw, start):
    assert pd.isna(rebuild_group_end(raw, utc(start)))


# ---- TAF: products and group periods (parity with src/transform/parse_taf.py) -------------

def taf_raw(groups: list[tuple]) -> pd.DataFrame:
    """(product_id, ftype, fx_valid, fx_valid_end, raw) rows of station ATL, in file order."""
    df = pd.DataFrame(groups, columns=["product_id", "ftype", "fx_valid", "fx_valid_end", "raw"])
    for col in ["fx_valid", "fx_valid_end"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    # issue time = the first 12 digits of the product_id (as in the IEM files)
    df["issued"] = pd.to_datetime(df["product_id"].str[:12], format="%Y%m%d%H%M", utc=True)
    df.insert(0, "station", "ATL")
    df.insert(1, "icao", "KATL")
    df.insert(2, "iem_station", "KATL")
    df["file_row"] = range(len(df))
    df["is_base"] = df["ftype"].isin(["Observation", "Forecast"])
    return df


R1 = "202507011120-KFFC-FTUS42-TAFATL"
A1 = "202507011335-KFFC-FTUS42-TAFATL-AAA"
C1 = "202507011335-KFFC-FTUS42-TAFATL-CCA"
TAF = taf_raw([
    (R1, "Observation", "2025-07-01 11:20", None, "27008KT P6SM BKN035"),
    (R1, "Forecast", "2025-07-01 18:00", None, "FM011800 29012G22KT P6SM SCT040"),
    (R1, "Temporary", "2025-07-01 19:00", "2025-07-01 23:00", "0119/0123 3SM TSRA BKN030CB"),
    (R1, "Forecast", "2025-07-02 06:00", None, "FM020600 VRB03KT P6SM SKC"),    # file order
    (R1, "Forecast", "2025-07-02 01:00", None, "FM020100 18005KT P6SM FEW250"),  # != time order
    (R1, "Probability 30", "2025-07-02 02:00", "2025-07-02 06:00", "PROB30 0202/0206 2SM TSRA"),
    (A1, "Observation", "2025-07-01 13:35", None, "28010KT P6SM SCT040"),
    (A1, "Forecast", "2025-07-01 20:00", None, "FM012000 30012KT P6SM BKN050"),
    (C1, "Observation", "2025-07-01 13:35", None, "28010KT P6SM SCT045"),
    (C1, "Forecast", "2025-07-01 20:00", None, "FM012000 30012KT P6SM BKN055"),
    (C1, "Probability 30", "2025-07-01 20:00", "2025-07-01 17:00", "PROB30 0120/0124 TSRA"),
])


def test_fix_periods_rebuilds_end_before_start():
    fixed = fix_periods(TAF)
    row = fixed[fixed["raw"].str.startswith("PROB30 0120/0124")].iloc[0]
    assert row["period_rebuilt"] and not row["period_bad"]
    assert row["fx_valid_end"] == utc("2025-07-02 00:00")
    assert row["fx_valid_end_iem"] == utc("2025-07-01 17:00")      # IEM's value kept
    assert fixed["period_rebuilt"].sum() == 1


def test_product_tie_rule_matches_latest_taf_at_or_before(con):
    """Parity: the kept product of each issue time = the one latest_taf_at_or_before picks."""
    products, groups = products_and_groups(con, fix_periods(TAF))
    kept = products[products["keep"]].set_index("issued")["product_id"]
    iem_like = TAF.rename(columns={"issued": "valid"})
    for issued, product_id in kept.items():
        assert latest_taf_at_or_before(iem_like, issued)["product_id"].iloc[0] == product_id
    assert set(kept) == {R1, C1}                          # the correction beat the amendment
    assert products.loc[~products["keep"], "product_id"].tolist() == [A1]
    assert set(groups["product_id"]) == {R1, C1}          # A1's groups left with A1


def test_sql_group_periods_match_taf_groups_in_order(con):
    """Parity: g_from / g_until from taf_groups.sql == from / until of taf_groups_in_order."""
    fixed = fix_periods(TAF)
    _, groups = products_and_groups(con, fixed)
    for product_id, sql_rows in groups.groupby("product_id"):
        rows = fixed[fixed["product_id"] == product_id].rename(columns={"issued": "valid"})
        expected = taf_groups_in_order(rows).set_index("raw")
        got = sql_rows.set_index("raw")
        assert set(got.index) == set(expected.index)
        for raw in expected.index:
            assert got.loc[raw, "g_from"] == expected.loc[raw, "from"], raw
            assert got.loc[raw, "g_until"] == expected.loc[raw, "until"], raw
    r1 = groups[groups["product_id"] == R1].set_index("raw")
    assert r1.loc["FM020100 18005KT P6SM FEW250", "g_until"] == utc("2025-07-02 06:00")
    assert r1.loc["FM020600 VRB03KT P6SM SKC", "g_until"] == utc("2025-07-02 11:20")  # +24 h
    assert not r1["beyond_horizon"].any()


def test_two_stations_sharing_one_product_id(con):
    """One NWS bulletin, two airports (real case: TTN's TAF has id ...-TAFABE): a TAF is
    (station, product_id), so each station keeps its own groups and periods."""
    abe = taf_raw([(R1, "Observation", "2025-07-01 11:20", None, "26006KT P6SM BKN050"),
                   (R1, "Forecast", "2025-07-01 14:00", None, "FM011400 30010KT P6SM")])
    ttn = taf_raw([(R1, "Observation", "2025-07-01 11:20", None, "28004KT P6SM SCT060"),
                   (R1, "Forecast", "2025-07-01 13:00", None, "FM011300 31010KT P6SM")])
    ttn["station"], ttn["icao"], ttn["iem_station"] = "TTN", "KTTN", "KTTN"
    products, groups = products_and_groups(con, fix_periods(pd.concat([abe, ttn],
                                                                      ignore_index=True)))
    assert products["keep"].all() and len(products) == 2
    first = groups[~groups["raw"].str.startswith("FM")].set_index("station")["g_until"]
    assert first["ATL"] == utc("2025-07-01 14:00") and first["TTN"] == utc("2025-07-01 13:00")


def test_group_starting_after_24h_is_flagged(con):
    taf = taf_raw([(R1, "Observation", "2025-07-01 11:20", None, "27008KT P6SM BKN035"),
                   (R1, "Forecast", "2025-07-02 14:00", None, "FM021400 18005KT P6SM SKC")])
    _, groups = products_and_groups(con, fix_periods(taf))
    assert groups["beyond_horizon"].tolist() == [False, True]


# ---- TAF: numbers of one group ------------------------------------------------------------

def test_parse_taf_group_wind():
    vrb = parse_taf_group("VRB03KT P6SM SKC", "Observation")
    assert math.isnan(vrb["wind_dir"]) and vrb["wind_vrb"] and vrb["wind_kt"] == 3
    gust = parse_taf_group("FM011800 24015G25KT P6SM SCT040", "Forecast")
    assert (gust["wind_dir"], gust["wind_kt"], gust["gust_kt"]) == (240, 15, 25)
    assert math.isnan(parse_taf_group("27008KT P6SM", "Forecast")["gust_kt"])   # no gust
    shear = parse_taf_group("27008KT P6SM SKC WS020/27045KT", "Forecast")
    assert shear["wind_kt"] == 8                       # wind shear is not the surface wind


@pytest.mark.parametrize("raw, miles, plus", [
    ("27008KT P6SM SKC", 6.0, True), ("27008KT 1/2SM FG", 0.5, False),
    ("27008KT 1 1/2SM BR", 1.5, False), ("0119/0123 3SM TSRA", 3.0, False),
])
def test_parse_taf_group_visibility(raw, miles, plus):
    out = parse_taf_group(raw, "Forecast")
    assert out["vis_sm"] == miles and out["vis_plus"] == plus


def test_parse_taf_group_ceiling_and_weather():
    assert parse_taf_group("27008KT 2SM BR SCT002 BKN004 OVC010", "Forecast")["ceiling_ft"] == 400
    assert parse_taf_group("27008KT 1/4SM FG VV002", "Forecast")["ceiling_ft"] == 200
    assert math.isnan(parse_taf_group("27008KT P6SM FEW250", "Forecast")["ceiling_ft"])
    storm = parse_taf_group("0119/0123 3SM -TSRA BKN030CB", "Temporary")
    assert storm["ts"] and storm["precip"] and storm["is_tempo"] and math.isnan(storm["prob"])
    assert not parse_taf_group("27008KT P6SM VCSH BKN040CB", "Forecast")["precip"]


def test_parse_taf_group_probability_and_missing_values():
    prob = parse_taf_group("PROB30 0202/0206 2SM TSRA", "Probability 30")
    assert prob["prob"] == 30 and not prob["is_tempo"]
    assert math.isnan(prob["wind_kt"])          # not written = same as the base group
    assert parse_taf_group("FM011800 29012KT P6SM", "Forecast")["prob"] == 100
    nil = parse_taf_group("NIL", "Observation")
    assert math.isnan(nil["wind_kt"]) and math.isnan(nil["vis_sm"]) and not nil["ts"]


# ---- radar features ----------------------------------------------------------------------

def test_radar_features_clear_sky_is_not_missing():
    f = crop_features(np.zeros((384, 384), dtype=np.uint8))
    assert f["share_ge20"] == f["share_ge40"] == f["share_ge50"] == 0.0
    assert f["max_dbz"] == f["max_dbz_near"] == NO_ECHO_DBZ == -35 and f["n_255"] == 0


def test_radar_features_outside_image_is_missing():
    f = crop_features(np.full((384, 384), 255, dtype=np.uint8))
    assert all(math.isnan(f[k]) for k in ["share_ge20", "share_ge40", "max_dbz", "max_dbz_near"])
    assert f["n_255"] == 384 * 384


def test_radar_features_storm_near_the_airport():
    arr = np.zeros((384, 384), dtype=np.uint8)
    arr[190:195, 190:195] = 150                       # 150 x 0.5 - 32.5 = 42.5 dBZ, 25 pixels
    f = crop_features(arr)
    assert f["share_ge40"] == pytest.approx(100 * 25 / 384**2) and f["share_ge50"] == 0
    assert f["max_dbz"] == f["max_dbz_near"] == 42.5


def test_radar_features_far_storm_and_cap():
    arr = np.zeros((384, 384), dtype=np.uint8)
    arr[10, 10] = 249                                 # 92 dBZ artefact far from the airport
    arr[:5, :] = 255                                  # 5 rows outside the image
    f = crop_features(arr)
    assert f["max_dbz"] == 75.0                       # capped
    assert f["max_dbz_near"] == NO_ECHO_DBZ           # nothing within ~11 km
    assert f["n_255"] == 5 * 384


def test_attach_published_one_image_many_crops():
    """Every crop of an hour gets the publication time of that hour's national image; an hour
    without publication time stays NaT; no crop is added or dropped."""
    hours = pd.to_datetime(["2025-07-01 16:00", "2025-07-01 17:00", "2025-07-01 17:00",
                            "2025-07-01 18:00"], utc=True)
    features = pd.DataFrame({"crop_key": ["ATL_2025070116", "ATL_2025070117", "MCI_2025070117",
                                          "ATL_2025070118"], "hour_utc": hours})
    publish = pd.DataFrame({
        "stamp_utc": pd.to_datetime(["2025-07-01 16:00", "2025-07-01 17:00"], utc=True)
        .astype("datetime64[us, UTC]"),
        "published_utc": pd.to_datetime(["2025-07-01 15:58:59", "2025-07-01 16:58:59"], utc=True)
        .astype("datetime64[us, UTC]")})
    out = attach_published(features, publish)
    assert out["crop_key"].tolist() == features["crop_key"].tolist()
    assert out["published_utc"].iloc[1] == out["published_utc"].iloc[2] == pd.Timestamp(
        "2025-07-01 16:58:59", tz="UTC")
    assert pd.isna(out["published_utc"].iloc[3]) and str(out["published_utc"].dt.tz) == "UTC"
