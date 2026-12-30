"""Tests of the replay demo's data layer (src/models/demo_data.py) and page (app/streamlit_app.py):
colours follow the frozen thresholds, flight keys parse, one flight's texts are found, a missing
radar image is said plainly, and neither file writes anything or lifts the test lock.

Hand-made inputs only, except the tests marked data (they read the real results and skip when
the test months have not been scored yet).
"""
import ast
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingest.utils import load_config
from src.models import demo_data as d
from src.models import production, test_scoring
from src.transform import load

ROOT = Path(__file__).resolve().parents[1]
NEW_FILES = [ROOT / "src" / "models" / "demo_data.py", ROOT / "app" / "streamlit_app.py"]
TH = {"best_f1": 0.30, "cheapest_cost": 0.15}


# ---- colours -------------------------------------------------------------------------------------

def test_colours_follow_the_frozen_thresholds():
    chances = [0.0, 0.1499, 0.15, 0.2999, 0.30, 0.95]
    assert list(d.risk_colours(chances, TH)) == [d.GREEN, d.GREEN, d.ORANGE, d.ORANGE, d.RED,
                                                 d.RED]
    assert d.risk_colour(0.30, TH) == d.RED
    legend = d.legend_text(TH)
    assert "15%" in legend[0] and "30%" in legend[2] and len(legend) == 3


def test_colours_refuse_thresholds_in_the_wrong_order():
    with pytest.raises(ValueError):
        d.risk_colours([0.2], {"best_f1": 0.1, "cheapest_cost": 0.2})


def test_production_thresholds_are_read_from_the_freeze(monkeypatch):
    freeze = {"models": [
        {"run": "a", "label": "A", "production": False,
         "thresholds": {"best_f1": 0.5, "cheapest_cost": 0.2}},
        {"run": "avg", "label": "Average", "production": True,
         "thresholds": {"best_f1": 0.2951, "cheapest_cost": 0.1503}}]}
    monkeypatch.setattr(production, "read_freeze", lambda cfg: freeze)
    th = d.production_thresholds({"results_dir": "unused"})
    assert th == {"best_f1": 0.2951, "cheapest_cost": 0.1503, "run": "avg", "label": "Average"}
    freeze["models"][0]["production"] = True
    with pytest.raises(ValueError):
        d.production_thresholds({"results_dir": "unused"})


# ---- flight keys ---------------------------------------------------------------------------------

def test_flight_keys_parse():
    p = d.parse_flight_key("2026-04-01|WN|418|ATL|MCI|1500")
    assert p == {"date": "2026-04-01", "airline": "WN", "number": "418", "origin": "ATL",
                 "dest": "MCI", "local_time": "15:00"}
    assert d.local_departure("2026-04-01|DL|1|ATL|JFK|0009") == "00:09"
    assert d.flight_label("2024-08-25|F9||MIA|ATL|0600") == "F9 MIA → ATL"   # no number in BTS
    assert d.next_flight_text("2026-04-01|WN|974|MCI|LAS|1705") == \
        "WN 974 MCI → LAS, 2026-04-01 at 17:05 local"
    assert d.parse_flight_key(None) is None and d.parse_flight_key(np.nan) is None
    assert d.next_flight_text(None).startswith("no next flight")
    with pytest.raises(ValueError):
        d.parse_flight_key("2026-04-01|WN|418")


def test_local_departures_vectorised_equals_one_by_one():
    keys = pd.Series(["2026-04-01|WN|418|ATL|MCI|1500", "2026-04-01|DL|1|ATL|JFK|0009",
                      "2024-08-25|F9||MIA|ATL|0600"])
    assert list(d.local_departures(keys)) == [d.local_departure(k) for k in keys]


# ---- one day -------------------------------------------------------------------------------------

def day_frame() -> pd.DataFrame:
    import datetime as dt
    day1, day2 = dt.date(2026, 4, 1), dt.date(2026, 4, 2)
    keys = ["2026-04-01|DL|2|ATL|JFK|1800", "2026-04-01|AA|1|ATL|MIA|0600",
            "2026-04-01|UA|3|DEN|SFO|0700", "2026-04-02|DL|4|ATL|LGA|0900"]
    return pd.DataFrame({
        "id_flight_key": keys, "id_date": [day1, day1, day1, day2],
        "id_origin": ["ATL", "ATL", "DEN", "ATL"], "id_dest": ["JFK", "MIA", "SFO", "LGA"],
        "aux_origin_storm_day": [True, True, False, False],
        "local_time": d.local_departures(pd.Series(keys)),
        "late_average": [0.40, 0.10, 0.20, 0.16], "pred_average": [12.0, -3.0, 1.0, 2.0],
        "pred_xgboost": [10.0, -5.0, 0.0, 1.0],
        "y_dep_delay": [30.0, -3.0, 5.0, 20.0], "y_dep_del15": [1.0, 0.0, 0.0, 1.0]})


def test_one_day_of_one_hub():
    f = day_frame()
    import datetime as dt
    day = d.day_flights(f, dt.date(2026, 4, 1), "ATL")
    assert list(day["local_time"]) == ["06:00", "18:00"]           # by local departure time
    table = d.day_table(day, TH)
    assert list(table["flight"]) == ["AA 1 ATL → MIA", "DL 2 ATL → JFK"]
    assert list(table["risk"]) == ["🟢 low", "🔴 alert"]
    assert list(table["chance of 15+ min"]) == pytest.approx([10.0, 40.0])   # one decimal
    s = d.day_summary(day)
    assert s["flights"] == 2 and s["late_share"] == 0.5
    assert s["mae_average"] == pytest.approx((18 + 0) / 2)
    assert s["mae_xgboost"] == pytest.approx((20 + 2) / 2)
    assert d.storm_days(f, "ATL") == [dt.date(2026, 4, 1)] and d.storm_days(f, "DEN") == []
    assert d.day_summary(day.iloc[:0])["flights"] == 0


# ---- one flight ----------------------------------------------------------------------------------

def flight(**changes) -> pd.Series:
    row = {"x_prev_status": "in the air", "x_prev_dep_delay": 12.0, "x_prev_arr_delay": np.nan,
           "x_prev_known_min_delay": 12.0, "x_buffer_min": 45.0, "x_chain_leg_number": 3.0,
           "x_chain_max_known_delay": 12.0, "x_net_late_share": 0.25, "x_net_n_flights": 40.0,
           "x_o_metar_ts_weather": 0.0, "x_o_metar_ts_remarks": 1.0, "x_o_taf_ts": 1.0,
           "x_d_metar_ts_weather": np.nan, "x_d_taf_ts": 0.0, "x_o_radar_share_ge40": 1.234,
           "x_d_radar_share_ge40": np.nan, "aux_CarrierDelay": 0.0, "aux_WeatherDelay": 40.0,
           "aux_NASDelay": 10.0, "aux_SecurityDelay": 0.0, "aux_LateAircraftDelay": np.nan,
           "aux_ArrDelay": 55.0, "aux_prev_break_reason_sched": np.nan,
           "pred_average": 8.0, "late_average": 0.31, "pred_xgboost": 6.0,
           "late_xgboost": 0.28, "pred_fusion": 10.0, "late_fusion": 0.34}
    row.update(changes)
    return pd.Series(row)


def test_known_inputs_say_only_what_was_known():
    known = dict(d.known_inputs(flight()))
    assert known["previous leg of the aircraft"] == "in the air, left +12 min vs schedule"
    assert known["planned ground time (buffer)"] == "45 min"
    assert known["origin METAR: thunderstorm in the remarks"] == "yes"
    assert known["destination METAR: thunderstorm now"] == "unknown"
    assert known["origin radar: share of the crop at 40+ dBZ"] == "1.23 %"
    assert known["destination radar: share of the crop at 40+ dBZ"] == "no image"
    assert known["origin: departures already known 15+ min late"] == "25% of 40 departures"
    broken = dict(d.known_inputs(flight(x_prev_status="broken link", x_buffer_min=np.nan,
                                        aux_prev_break_reason_sched="airport_mismatch")))
    # the aircraft-swap detail stays out of the inputs (analysis only)
    assert "mismatch" not in " ".join(broken.values())
    assert broken["planned ground time (buffer)"] == "none (no valid previous leg)"


@pytest.mark.parametrize(("left", "landed", "text"), [
    (-10.0, 54.0, "arrived, +54 min vs schedule (left -10 min)"),
    (40.0, -1.0, "arrived, -1 min vs schedule (left +40 min)"),
    (np.nan, 54.0, "arrived, +54 min vs schedule"),
    (-10.0, np.nan, "arrived, left -10 min vs schedule"),
    (np.nan, np.nan, "arrived")])
def test_a_landed_previous_leg_shows_its_two_delays(left, landed, text):
    """One delay can hide the other: this aircraft left early and landed late."""
    row = flight(x_prev_status="arrived", x_prev_dep_delay=left, x_prev_arr_delay=landed)
    assert dict(d.known_inputs(row))["previous leg of the aircraft"] == text


def test_bts_records_and_the_three_models():
    after = dict(d.bts_after_flight(flight()))
    assert list(after)[:2] == ["cause: weather", "cause: air traffic system"]   # largest first
    assert after["arrival delay"] == "+55 min"
    none = dict(d.bts_after_flight(flight(aux_WeatherDelay=0.0, aux_NASDelay=np.nan)))
    assert none["causes"].startswith("none recorded")
    assert d.three_models_text(flight()) == ("average (production) 8 min / 31 % · XGBoost "
                                             "6 min / 28 % · fusion 10 min / 34 %")
    near_sure = d.three_models_text(flight(late_average=0.9952, late_fusion=0.004))
    assert "/ 99.5 %" in near_sure and "/ 0.4 %" in near_sure


@pytest.mark.parametrize("p, text", [(0.9952, "99.5 %"), (0.2425, "24 %"), (0.004, "0.4 %"),
                                     (1.0, "100 %"), (0.0, "0 %"), (0.01, "1 %"),
                                     (0.99, "99.0 %"), (0.9899, "99 %"), (0.0099, "1.0 %")])
def test_chance_text(p, text):
    assert d.chance_text(p) == text


def test_chance_text_never_says_certain_unless_it_is():
    assert d.chance_text(0.99999) == "> 99.9 %"
    assert d.chance_text(0.00001) == "< 0.1 %"
    assert d.chance_text(np.nan) == "–"
    for p in np.linspace(1e-6, 1 - 1e-6, 20_001):
        assert d.chance_text(p) not in ("100 %", "0 %", "100.0 %", "0.0 %")


def write_units(tmp_path: Path) -> dict:
    cfg = {"phase3_dir": str(tmp_path / "phase3")}
    folder = d.units_dir(cfg)
    folder.mkdir(parents=True)
    pd.DataFrame({"id_flight_key": ["k1", "k2"], "id_split": ["test", "test"],
                  "o_metar": ["ATL|1", "ATL|2"], "o_taf": ["ATL|t1", None],
                  "d_metar": ["JFK|1", None], "d_taf": [None, None],
                  "o_radar": [None, None], "d_radar": [None, None]}
                 ).to_parquet(folder / "flight_units.parquet")
    pd.DataFrame({"unit_key": ["ATL|1", "ATL|2", "JFK|1"], "decoded": ["calm", "rain", "fog"],
                  "raw": ["KATL 1", "KATL 2", "KJFK 1"]}).to_parquet(folder / "metar_units.parquet")
    pd.DataFrame({"unit_key": ["ATL|t1"], "decoded": ["storm later"], "raw": ["TS"]}
                 ).to_parquet(folder / "taf_units.parquet")
    return cfg


def test_one_flight_text_lookup(tmp_path):
    cfg = write_units(tmp_path)
    texts = d.weather_texts(cfg, "k1")
    assert [(t["side"], t["kind"], t["decoded"]) for t in texts] == [
        ("origin", "METAR", "calm"), ("origin", "TAF", "storm later"),
        ("destination", "METAR", "fog"), ("destination", "TAF", None)]
    assert texts[0]["raw"] == "KATL 1" and texts[3]["unit_key"] is None
    second = d.weather_texts(cfg, "k2")
    assert second[0]["decoded"] == "rain" and second[1]["decoded"] is None
    with pytest.raises(ValueError):
        d.weather_texts(cfg, "unknown flight")


# ---- radar ---------------------------------------------------------------------------------------

def hex_of(pixel) -> str:
    return "#" + "".join(f"{int(v):02x}" for v in pixel)


def test_crop_colours():
    crop = np.zeros((4, 4), dtype=np.uint8)
    crop[0, 0] = 255                          # outside the image
    crop[0, 1] = int((50 + 32.5) / 0.5)       # 50 dBZ
    crop[0, 2] = int((10 + 32.5) / 0.5)       # 10 dBZ
    crop[0, 3] = int((0 + 32.5) / 0.5)        # 0 dBZ: under the first edge
    rgb = d.crop_rgb(crop)
    hexes = [hex_of(rgb[0, i]) for i in range(4)]
    assert hexes == [d.OUTSIDE_COLOUR, d.DBZ_COLOURS[4], d.DBZ_COLOURS[0], d.NO_ECHO_COLOUR]
    assert hex_of(rgb[1, 1]) == d.NO_ECHO_COLOUR       # 0 = no echo
    legend = d.dbz_legend()
    assert legend[0][0] == d.NO_ECHO_COLOUR and legend[-1][0] == d.OUTSIDE_COLOUR
    assert len(legend) == len(d.DBZ_COLOURS) + 2


def test_missing_radar_is_said_plainly(monkeypatch):
    def never(*args, **kwargs):
        raise AssertionError("the crop must not be read when Gold says it was not usable")
    monkeypatch.setattr(load, "load_crop", never)
    gap = d.radar_image({}, "ATL_2026040120", "image missing on server")
    assert gap["rgb"] is None and "April 2026 gap" in gap["reason"]
    assert gap["hour"] == pd.Timestamp("2026-04-01 20:00", tz="UTC")
    late = d.radar_image({}, "ATL_2026051213", "published after T_pred")
    assert late["rgb"] is None and "after T_pred" in late["reason"]
    outside = d.radar_image({}, "HNL_2026040120", "airport outside radar")
    assert "outside" in outside["reason"]
    assert d.radar_image({}, None, None)["reason"].startswith("no radar frame")
    assert d.radar_image({}, np.nan, np.nan)["rgb"] is None


def test_usable_radar_is_read_and_coloured(monkeypatch):
    seen = {}

    def fake(iata, hour, cfg):
        seen["args"] = (iata, hour)
        return np.zeros((384, 384), dtype=np.uint8), load.CROP_OK
    monkeypatch.setattr(load, "load_crop", fake)
    image = d.radar_image({}, "ATL_2026070118", "ok")
    assert seen["args"] == ("ATL", pd.Timestamp("2026-07-01 18:00", tz="UTC"))
    assert image["rgb"].shape == (384, 384, 3) and image["reason"] is None
    assert hex_of(image["rgb"][192, 192]) == "#191919"            # the airport cross
    assert hex_of(image["rgb"][0, 0]) == d.NO_ECHO_COLOUR
    monkeypatch.setattr(load, "load_crop", lambda *a: (None, load.CROP_NOT_IN_FILE))
    assert d.radar_image({}, "ATL_2026070118", "ok")["reason"].startswith("no crop")


# ---- the new files never write and never lift the test lock --------------------------------------

WRITE_CALLS = {"to_parquet", "to_csv", "to_json", "write_text", "write_bytes", "mkdir",
               "unlink", "rename", "rmtree", "savefig", "savez",
               "write_table", "touch", "makedirs"}


@pytest.mark.parametrize("path", NEW_FILES, ids=lambda p: p.name)
def test_no_write_call_and_no_test_unlock(path):
    source = path.read_text(encoding="utf-8")
    assert not re.search(r"allow_test\s*=\s*True", source)
    tree = ast.parse(source)
    calls = {node.func.attr if isinstance(node.func, ast.Attribute)
             else getattr(node.func, "id", "")
             for node in ast.walk(tree) if isinstance(node, ast.Call)}
    assert not calls & WRITE_CALLS, calls & WRITE_CALLS
    for node in ast.walk(tree):                 # no open() for writing
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "open":
            modes = [a.value for a in node.args[1:2] if isinstance(a, ast.Constant)]
            assert not any(set(m) & set("wax+") for m in modes)
    imported = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    assert not imported & {"src.models.test_scoring", "src.models.train_baselines",
                           "src.models.fusion"}   # no scoring or training code


def test_the_page_puts_the_repo_on_the_path_before_importing_src():
    source = NEW_FILES[1].read_text(encoding="utf-8")
    assert source.index("sys.path.insert") < source.index("from src.")
    assert "parents[1]" in source and "st.cache_resource" in source


# ---- the real test months (skip until they are scored) -------------------------------------------

@pytest.fixture(scope="module")
def real():
    cfg = load_config()
    if not (production.results_dir(cfg) / test_scoring.MARKER_FILE).exists():
        pytest.skip("the test months have not been scored yet")
    return cfg, d.load_frame(cfg)


@pytest.mark.data
def test_the_real_frame_holds_every_test_flight(real):
    cfg, f = real
    assert f["id_flight_key"].is_unique and len(f) == 1_181_748
    assert (f["local_time"].str.len() == 5).all()
    th = d.production_thresholds(cfg)
    assert 0 < th["cheapest_cost"] <= th["best_f1"] < 1
    assert th["run"] == production.AVERAGE_RUN


@pytest.mark.data
def test_one_real_flight(real):
    cfg, f = real
    gap = f[f["radar_gap"] & (f["id_origin"] == "ATL")
            & f["aux_o_radar_status_lag0"].eq("image missing on server")].iloc[0]
    image = d.radar_image(cfg, gap["id_o_crop_key_lag0"], gap["aux_o_radar_status_lag0"])
    assert image["rgb"] is None and "gap" in image["reason"]
    texts = d.weather_texts(cfg, gap["id_flight_key"])
    assert texts[0]["decoded"] and texts[0]["raw"].startswith("KATL")
    ok = f[f["aux_o_radar_status_lag0"].eq("ok")].iloc[0]
    image = d.radar_image(cfg, ok["id_o_crop_key_lag0"], "ok")
    assert image["rgb"].shape == (384, 384, 3)
