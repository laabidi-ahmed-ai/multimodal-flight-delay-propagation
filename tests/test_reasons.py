"""Tests of the reasons of a prediction (src/explain/): every input is in one group, the groups add
up to the raw prediction, a missing source is called missing, and only real facts are given.

Hand-made rows and a small XGBoost model, so the CI runs them without data. The tests on the real
model and the three example flights are in tests/test_api.py (marked data).
"""
import numpy as np
import pandas as pd
import pytest

from src.explain import global_view, reasons
from src.ingest.utils import load_config
from src.models import boosting, data, demo_data, fusion
from src.transform import load

LEVELS = {"x_airline": ["DL", "UA"], "x_origin": ["ATL", "ORD"], "x_dest": ["LAX", "MIA"],
          "x_prev_status": ["arrived", "broken link", "in the air", "late, still on the ground",
                            "no previous leg", "not due yet"],
          "x_o_taf_kind": ["amendment", "routine"], "x_d_taf_kind": ["amendment", "routine"]}
WEATHER = {"metar_ok": 1, "metar_age_min": 38, "metar_wind_kt": 12, "metar_gust_kt": 25,
           "metar_vis_sm": 0.75, "metar_ceiling_ft": 1200, "metar_ts_weather": 1,
           "metar_ts_remarks": 0, "metar_precip": 1, "metar_is_special": 0, "metar_maintenance": 0,
           "taf_covered": 1, "taf_age_h": 1.25, "taf_kind": "routine", "taf_wind_kt": 10,
           "taf_gust_kt": np.nan, "taf_vis_sm": 6, "taf_ceiling_ft": np.nan, "taf_ts": 1,
           "taf_ts_temp_only": 1, "taf_ts_max_prob": 30, "taf_vis_min": 2, "taf_ceiling_min": 800,
           "taf_gust_max": 30, "taf_precip": 1, "radar_share_ge20": 12.5, "radar_share_ge40": 1.234,
           "radar_max_dbz_near": 48, "radar_trend_ge40": 0.5, "radar_n_frames": 3}
FLIGHT = {"x_airline": "UA", "x_origin": "ORD", "x_dest": "LAX", "x_dep_hour_local": 14,
          "x_weekday": 5, "x_month": 2, "x_crs_elapsed_min": 277, "x_distance": 1744,
          "x_days_to_holiday": 7, "x_is_holiday": 0, "x_traffic_origin_dep_1h": 50,
          "x_traffic_origin_dep_3h": 146, "x_traffic_dest_arr_1h": 29, "x_has_prev": 1,
          "x_buffer_min": 78, "x_prev_status": "late, still on the ground",
          "x_prev_dep_delay": np.nan, "x_prev_arr_delay": np.nan, "x_prev_known_min_delay": 120,
          "x_chain_leg_number": 3, "x_chain_hours": 4, "x_chain_max_known_delay": 120,
          "x_net_n_flights": 86, "x_net_late_share": 0.2,
          **{f"x_{side}_{name}": value for side in "od" for name, value in WEATHER.items()}}


def without(letter: str, source: str) -> dict:
    """The changes Gold makes when a source is missing (the rule the training rows follow)."""
    return {name: fusion.missing_value(name) for name in data.FEATURES
            if name.startswith(f"x_{letter}_{source}_")}


NO_NEWEST_IMAGE = {f"x_o_radar_{name}": np.nan for name in ("share_ge20", "share_ge40",
                                                            "max_dbz_near", "trend_ge40")}
FIRST_FLIGHT = {"x_prev_status": "no previous leg", "x_has_prev": 0, "x_buffer_min": np.nan,
                "x_prev_known_min_delay": np.nan, "x_chain_leg_number": 1, "x_chain_hours": 0,
                "x_chain_max_known_delay": np.nan}
CASES = {"everything known": {}, "no origin METAR": without("o", "metar"),
         "no destination TAF": without("d", "taf"), "no origin radar": without("o", "radar"),
         "newest image missing": {**NO_NEWEST_IMAGE, "x_o_radar_n_frames": 2},
         "no earlier flight": FIRST_FLIGHT, "status never seen": {"x_prev_status": None},
         "nothing but the schedule": {**FIRST_FLIGHT, **{
             name: value for letter in "od" for source in ("metar", "taf", "radar")
             for name, value in without(letter, source).items()}}}


def model_rows(*changes: dict) -> pd.DataFrame:
    """The hand-made flight, once per dict of changes, as a model reads it."""
    rows = pd.DataFrame([{**FLIGHT, **change} for change in changes])[list(data.FEATURES)]
    numbers = [name for name in data.FEATURES if name not in data.CATEGORICAL]
    return data.apply_categories(rows.astype(dict.fromkeys(numbers, "float32")), LEVELS)


def words_of(changes: dict) -> dict[str, str]:
    return {fact.label: fact.value for fact in reasons.facts(model_rows(changes).iloc[0])}


def pushed(**weights) -> pd.DataFrame:
    """A line of contributions where only the given inputs did something."""
    line = dict.fromkeys(data.FEATURES, 0.0) | weights | {reasons.BASE: -1.2}
    return pd.DataFrame([line])


# ---- groups and contributions --------------------------------------------------------------------

def test_every_input_is_in_one_group():
    inputs = [name for names in reasons.GROUPS.values() for name in names]
    assert sorted(inputs) == sorted(data.FEATURES) and len(reasons.GROUPS) == 8


@pytest.mark.parametrize("case", CASES)
def test_every_input_is_behind_one_fact_of_its_group(case):
    """Whatever is missing, no contribution is lost and none is counted twice."""
    facts = reasons.facts(model_rows(CASES[case]).iloc[0])
    assert sorted(name for fact in facts for name in fact.inputs) == sorted(data.FEATURES)
    assert all(len({reasons.GROUP_OF[name] for name in fact.inputs}) == 1 for fact in facts)
    assert len({fact.label for fact in facts}) == len(facts)          # a dict loses no fact


@pytest.fixture(scope="module")
def trained():
    """(model, rows): a small chance model on noisy flights, some of them without a source. It does
    not read the destination, like the real one."""
    rng = np.random.default_rng(0)
    rows = pd.concat([model_rows(*CASES.values())] * 40, ignore_index=True)
    numbers = [name for name in data.FEATURES if name not in data.CATEGORICAL]
    rows[numbers] += rng.normal(size=(len(rows), len(numbers))).astype("float32")
    rows = rows.drop(columns="x_dest")
    late = (rows["x_net_late_share"] + rows["x_o_taf_ts"].fillna(0)
            + rng.normal(size=len(rows)) > 1).astype(int)
    params = {**boosting.BASE_PARAMS, "max_depth": 4}
    return boosting.fit(rows, late, boosting.TASKS["late15"], params, n_rounds=20), rows


def test_the_groups_and_the_base_add_up_to_the_raw_prediction(trained):
    model, rows = trained
    table = reasons.contributions(model, rows)
    raw = reasons.group_totals(table).sum(axis=1) + table[reasons.BASE]
    chance = boosting.predict(model, rows)
    assert raw.to_numpy() == pytest.approx(np.log(chance / (1 - chance)), abs=1e-4)
    assert chance.std() > 0.1                                        # the model learned something


def test_each_contribution_goes_to_its_own_input(trained):
    """The labels of the small model were made from these two inputs: they must get the most. With
    the right total on the wrong inputs, every fact would be a false reason."""
    model, rows = trained
    size = reasons.contributions(model, rows).drop(columns=reasons.BASE).abs().mean()
    assert set(size.nlargest(2).index) == {"x_net_late_share", "x_o_taf_ts"}


def test_the_reasons_of_one_flight_add_up_too(trained):
    model, rows = trained
    for i in range(len(CASES)):
        table = reasons.contributions(model, rows.iloc[[i]])
        found = reasons.strongest_first(model_rows(list(CASES.values())[i]).iloc[0], table)
        total = table[reasons.BASE].iloc[0] + sum(reason["contribution"] for reason in found)
        assert 1 / (1 + np.exp(-total)) == pytest.approx(
            boosting.predict(model, rows.iloc[[i]])[0], abs=0.001)
        sizes = [abs(reason["contribution"]) for reason in found]
        assert sizes == sorted(sizes, reverse=True) and all(reason["facts"] for reason in found)


# ---- the reasons of one flight -------------------------------------------------------------------

def test_the_strongest_group_comes_first_with_its_direction():
    found = reasons.strongest_first(model_rows({}).iloc[0], pushed(
        x_prev_known_min_delay=1.5, x_chain_max_known_delay=0.9, x_net_late_share=-2.0,
        x_airline=0.3))
    assert [(r["group"], r["effect"], r["contribution"]) for r in found] == [
        ("the aircraft's previous flights", "raises", 2.4),
        ("delays already known at the origin", "lowers", -2.0),
        ("airline and route", "raises", 0.3)]                # a group that did nothing is absent
    assert found[0]["facts"] == {
        "previous leg of the aircraft": "still on the ground, at least 120 min late",
        "largest delay known on the chain": "+120 min"}
    assert found[1]["facts"] == {
        "origin: departures already known 15+ min late": "20% of 86 departures"}


def test_only_facts_that_push_the_same_way_and_count_are_given():
    found = reasons.strongest_first(model_rows({}).iloc[0], pushed(
        x_o_taf_gust_max=0.5, x_o_metar_ts_weather=1.0, x_o_radar_share_ge40=0.4,
        x_o_metar_vis_sm=0.3, x_o_metar_ceiling_ft=0.1, x_o_metar_wind_kt=-0.6))
    assert list(found[0]["facts"].items()) == [
        ("origin METAR: thunderstorm now", "yes"),
        ("origin TAF: wind forecast at departure",
         "10 kt, no gusts; gusts up to 30 kt in a temporary forecast"),
        ("origin radar: share of the crop at 40+ dBZ", "1.23 %")]                 # 3 at most
    found = reasons.strongest_first(model_rows({}).iloc[0], pushed(x_month=1.0, x_weekday=0.19))
    assert found[0]["facts"] == {"month": "February"}        # the day weighs under a fifth of it


def test_the_destination_is_never_a_reason_of_a_model_that_does_not_read_it(trained):
    model, rows = trained
    assert "x_dest" not in reasons.contributions(model, rows.iloc[[0]])
    table = pushed(x_airline=0.3).drop(columns="x_dest")
    assert reasons.strongest_first(model_rows({}).iloc[0], table)[0]["facts"] == {"airline": "UA"}


# ---- missing is not a fact about the weather -----------------------------------------------------

@pytest.mark.parametrize(("case", "label"), [
    ("no origin METAR", "origin METAR"), ("no destination TAF", "destination TAF"),
    ("no origin radar", "origin radar")])
def test_a_missing_source_is_called_missing_and_nothing_else(case, label):
    found = {name: value for name, value in words_of(CASES[case]).items()
             if name.startswith(label)}
    assert found == {label: "missing"}
    # whatever its empty inputs did to the model, the only fact given is that it is missing
    names = [name for name in CASES[case] if name.startswith("x_")]
    reason = reasons.strongest_first(model_rows(CASES[case]).iloc[0],
                                     pushed(**dict.fromkeys(names, 0.1)))[0]
    assert reason["effect"] == "raises" and reason["facts"] == {label: "missing"}


def test_a_missing_newest_image_gives_no_radar_number():
    words = words_of(CASES["newest image missing"])
    assert [name for name in words if name.startswith("origin radar")] == [
        "origin radar: newest image"]
    assert words["origin radar: newest image"] == "missing"
    trend = words_of({"x_o_radar_trend_ge40": np.nan, "x_o_radar_n_frames": 2})
    assert trend["origin radar: share of the crop at 40+ dBZ"] == "1.23 %"
    assert trend["origin radar: change of the 40+ dBZ share in 2 hours"].startswith("unknown")
    assert trend["origin radar: images"] == "2 of 3"


@pytest.mark.parametrize("case", ["no earlier flight", "status never seen"])
def test_unknown_earlier_flights_are_missing_not_a_first_leg(case):
    words = words_of(CASES[case])
    assert words["earlier flights of the aircraft"] == "missing"
    assert not any("chain" in name or "previous leg" in name for name in words)


def test_without_ground_time_the_reason_says_why():
    """The demo says "none (no valid previous leg)" in both cases. A night stop is not a missing
    flight. Its words are locked, so the reasons use another label."""
    broken = words_of({"x_prev_status": "broken link", "x_has_prev": 0, "x_buffer_min": np.nan})
    assert "planned ground time (buffer)" not in broken
    assert broken["no planned ground time"] == (
        "the aircraft's last stop is over 4 hours (a night, for example) or under 20 minutes, or "
        "its last flight ends at another airport")
    assert words_of(FIRST_FLIGHT)["no planned ground time"] == (
        "the earlier flights of the aircraft are missing")
    assert load_config()["chain_break_ground_time_hours"] == reasons.CHAIN_BREAK_HOURS


def test_a_value_never_seen_in_training_is_said():
    words = words_of({"x_airline": "ZZ", "x_o_taf_kind": "other"})
    assert words["airline"] == words["origin TAF: kind of forecast"] == "never seen in training"


# ---- the words -----------------------------------------------------------------------------------

def test_the_words_of_the_replay_demo_are_the_same():
    row = model_rows({}).iloc[0]
    assert dict(demo_data.known_inputs(row)).items() <= words_of({}).items()


def test_the_other_words():
    words = words_of({})
    for label, value in {
            "departure hour": "14:00 to 14:59, local time", "day of the week": "Saturday",
            "nearest major holiday": "7 days away or more", "distance": "1,744 miles",
            "time from the chain's first scheduled departure to this one": "4.0 h",
            "origin: departures scheduled in the 2 hours before T_pred": "86",
            "origin: departures scheduled in the hour of this departure": "50",
            "origin: departures scheduled from the hour before this departure to the hour after":
                "146",
            "destination: arrivals scheduled in the hour of this arrival": "29",
            "origin METAR: wind": "12 kt, gusts 25 kt", "origin METAR: visibility": "0.75 miles",
            "origin METAR: ceiling": "1,200 ft", "origin METAR: age at T_pred": "38 min",
            "destination TAF: lowest visibility forecast at arrival": "2 miles",
            "destination TAF: lowest ceiling forecast at arrival": "800 ft",
            "destination radar: strongest echo near the airport": "48 dBZ"}.items():
        assert words[label] == value
    # an empty gust or ceiling means none; an empty wind means that the report does not give it
    clear = words_of({"x_o_metar_gust_kt": np.nan, "x_o_metar_ceiling_ft": np.nan,
                      "x_d_metar_wind_kt": np.nan, "x_o_taf_vis_min": 6,
                      "x_o_radar_max_dbz_near": -35})
    assert clear["origin METAR: wind"] == "12 kt, no gusts"
    assert clear["origin METAR: ceiling"] == "none"
    assert clear["destination METAR: wind"] == "not reported"
    assert clear["origin TAF: lowest visibility forecast at departure"] == "6 miles or more"
    assert clear["origin radar: strongest echo near the airport"] == "none"


@pytest.mark.parametrize(("speed", "gust", "strongest", "text"), [
    (14, np.nan, 35, "14 kt, no gusts; gusts up to 35 kt in a temporary forecast"),
    (14, 20, 35, "14 kt, gusts 20 kt; gusts up to 35 kt in a temporary forecast"),
    (14, 20, 20, "14 kt, gusts 20 kt"), (14, np.nan, np.nan, "14 kt, no gusts"),
    (np.nan, np.nan, 40, "not reported; gusts up to 40 kt in a temporary forecast")])
def test_the_gust_of_a_temporary_forecast_is_said_apart(speed, gust, strongest, text):
    """The speed of the main forecast next to the gust of another one is a wind nobody forecast."""
    words = words_of({"x_d_taf_wind_kt": speed, "x_d_taf_gust_kt": gust,
                      "x_d_taf_gust_max": strongest})
    assert words["destination TAF: wind forecast at arrival"] == text


@pytest.mark.parametrize(("change", "text"), [(-0.001, "+0.00 points"), (0.001, "+0.00 points"),
                                              (-0.006, "-0.01 points")])
def test_a_tiny_change_of_the_radar_has_no_minus_sign(change, text):
    words = words_of({"x_o_radar_trend_ge40": change})
    assert words["origin radar: change of the 40+ dBZ share in 2 hours"] == text


@pytest.mark.parametrize(("dbz", "text"), [(-0.5, "0 dBZ"), (0, "0 dBZ"), (-0.6, "-1 dBZ"),
                                           (48, "48 dBZ"), (-35, "none"), (np.nan, "unknown")])
def test_a_weak_radar_echo_has_no_minus_sign(dbz, text):
    words = words_of({"x_o_radar_max_dbz_near": dbz})
    assert words["origin radar: strongest echo near the airport"] == text


@pytest.mark.parametrize(("days", "text"), [
    (-7, "7 days away or more"), (-2, "in 2 days"), (-1, "in 1 day"), (0, "today"),
    (1, "1 day ago"), (3, "3 days ago"), (7, "7 days away or more")])
def test_the_distance_to_a_holiday(days, text):
    assert reasons.holiday(float(days)) == text


@pytest.mark.parametrize(("xgboost", "fusion_chance", "warned"), [
    (0.30, 0.50, False), (0.30, 0.51, True), (0.71, 0.35, True), (0.97, 0.99, False)])
def test_two_models_far_apart_are_said(xgboost, fusion_chance, warned):
    text = reasons.disagreement(xgboost, fusion_chance)
    assert (text is not None) == warned
    if warned:
        assert f"XGBoost says {100 * xgboost:.0f} %, the fusion {100 * fusion_chance:.0f} %" in text


# ---- the global view -----------------------------------------------------------------------------

def test_the_table_of_the_groups():
    totals = reasons.group_totals(pd.concat([pushed(x_buffer_min=-1.0, x_month=0.5),
                                             pushed(x_buffer_min=0.2, x_month=0.5)]))
    drop = pd.Series({"x_buffer_min": 0.04, "x_month": 0.01, "x_weekday": 0.02})
    table = global_view.group_table(totals, drop)
    assert table.index[:2].tolist() == ["planned ground time", "date and time"]
    assert table["mean |contribution|"].iloc[:3].tolist() == pytest.approx([0.6, 0.5, 0.0])
    assert table["strongest for % of flights"].iloc[:3].tolist() == [50, 50, 0]
    assert table.loc["date and time", "ROC-AUC drop"] == pytest.approx(0.03)
    assert table.loc["date and time", "inputs"] == 2


def test_where_the_flights_without_a_radar_image_go():
    rows = pd.DataFrame({"x_dest": pd.Categorical(["HNL", "HNL", "SJU", "BOS", "BOS"]),
                         "x_d_radar_n_frames": [0, 0, 0, 0, 3],
                         "aux_d_radar_status_lag0": [load.CROP_OUTSIDE] * 3 + [
                             load.CROP_MISSING_IMAGE, load.CROP_OK]})
    assert global_view.without_radar(rows) == (4, 75.0, ["HNL", "SJU"])


@pytest.mark.parametrize("share", ["0", "-0.1", "1.01", "10", "nan", "a lot"])
def test_a_share_outside_0_to_1_is_refused(monkeypatch, capsys, share):
    monkeypatch.setattr("sys.argv", ["global_view", "--share", share])
    monkeypatch.setattr(global_view, "explain_sample", lambda *_: pytest.fail("it started"))
    with pytest.raises(SystemExit) as stop:
        global_view.main()
    assert stop.value.code == 2 and "--share" in capsys.readouterr().err


def test_the_agreement_of_the_two_models():
    found = global_view.agreement(np.array([0.1, 0.5, 0.2, 0.9]), np.array([0.1, 0.4, 0.6, 0.8]),
                                  alert=0.4)
    values = list(found.values())
    assert values[0] == 4 and values[3] == 3                     # averages 0.10, 0.45, 0.40, 0.85
    assert values[2] == 25 and values[4] == pytest.approx(100 / 3)            # the third flight
    assert values[5] == pytest.approx(200 / 3)                   # XGBoost alone misses the third
