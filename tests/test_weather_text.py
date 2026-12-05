"""Tests of the weather-text helpers: METAR features (never crash) and TAF text checks.

Hand-made report texts only (no data_dir file is read).
"""
import math

import pytest

from src.transform.parse_metar import parse_metar_features
from src.transform.parse_taf import taf_has_ts, taf_kind

STORM = ("KATL 151952Z 02004KT 10SM TS SCT060CB SCT100 BKN200 35/19 A3003 RMK AO2 TSB50 "
         "SLP157 OCNL LTGICCG VC NE T03500189")
GUSTY = ("KATL 011900Z 29014G27KT 1SM +TSRA SCT038CB BKN075 OVC110 29/21 A3000 RMK AO2 "
         "PK WND 29027/1854 RAB1859 T02940211 $")
CALM_HINT = "KATL 011652Z 26007KT 10SM SCT036TCU 31/21 A3002 RMK AO2 CB DSNT SE T03060206"


def test_metar_storm_report():
    f = parse_metar_features(STORM)
    assert f["parse_ok"] and f["ts_in_weather"] and f["ts_in_remarks"] and f["thunderstorm"]
    assert f["wind_kt"] == 4 and f["vis_sm"] == 10 and f["ceiling_ft"] == 20000
    assert math.isnan(f["gust_kt"])            # no gust reported: NaN, not 0
    assert not f["precip"]


def test_metar_gusts_heavy_rain():
    f = parse_metar_features(GUSTY)
    assert f["gust_kt"] == 27 and f["vis_sm"] == 1 and f["ceiling_ft"] == 7500
    assert f["ts_in_weather"] and f["precip"]


def test_metar_hint_only_in_remarks():
    f = parse_metar_features(CALM_HINT)
    assert not f["ts_in_weather"] and f["ts_in_remarks"] and f["thunderstorm"]
    assert math.isnan(f["ceiling_ft"])         # only SCT clouds: no ceiling


@pytest.mark.parametrize("bad", ["hello", "", None,
                                 "KATL 200937Z COR 080/05KT 1/2SM +TSRA FG BKN006 22/22 A3013"])
def test_metar_never_raises(bad):
    f = parse_metar_features(bad)
    assert f["parse_ok"] is False
    assert math.isnan(f["wind_kt"])


@pytest.mark.parametrize(("raw", "expected"), [
    ("PROB30 0118/0122 4SM -TSRA BR BKN040CB", True),
    ("TEMPO 0123/0203 VRB15G30KT 4SM TSRA OVC025CB", True),
    ("0123/0203 VRB15G30KT 4SM +TSRAGR OVC025CB", True),     # TEMPO row without the word
    ("FM011900 23008KT P6SM VCTS BKN040CB", True),
    ("FM011900 23008KT P6SM TS BKN040", True),
    ("FM012200 23008KT P6SM -SHRA BKN040CB BKN120", False),  # CB = cloud type, not weather
    ("23006KT P6SM VCSH FEW030 SCT100", False),
    ("TEMPO 1112/1115 3SM -RA BR BKN005", False),            # "TEMPO" is not "TS"
    ("FM020300 24006KT P6SM NSW SCT040", False),
    (None, False),
])
def test_taf_has_ts(raw, expected):
    assert taf_has_ts(raw) is expected


@pytest.mark.parametrize(("pid", "kind"), [
    ("202507011739-KFFC-FTUS42-TAFATL", "routine"),
    ("202507011608-KFFC-FTUS42-TAFATL-AAC", "amendment"),
    ("202507011608-KFFC-FTUS42-TAFATL-CCA", "correction"),
    ("202507011608-KFFC-FTUS42-TAFATL-RRA", "delayed"),
])
def test_taf_kind(pid, kind):
    assert taf_kind(pid) == kind
