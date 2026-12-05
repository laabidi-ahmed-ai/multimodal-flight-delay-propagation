"""Tests of the leakage-safe joins: METAR, TAF, radar frames, previous leg, link rules.

The rule behind all of them (Golden rule 2): nothing that happens after T_pred (minus the
availability margin) may reach the model. Hand-made inputs only (no data_dir file is read).
"""
import numpy as np
import pandas as pd
import pytest

from src.features.rotation import (
    ARRIVED,
    IN_THE_AIR,
    LATE_ON_GROUND,
    NO_DELAY_DATA,
    NOT_DUE,
    link_rules,
    neighbour_legs,
    previous_leg_status,
)
from src.transform.crop_radar import (
    crop_key,
    crop_to_dbz,
    cut_crop,
    latlon_to_pixel,
    radar_frame_hours,
    share_at_least,
)
from src.transform.parse_metar import last_metar_at_or_before
from src.transform.parse_taf import latest_taf_at_or_before, taf_groups_at, taf_groups_in_order

T_PRED = pd.Timestamp("2025-07-01 17:00", tz="UTC")


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


# ---- METAR: last report at or before T_pred -------------------------------------------------

METARS = pd.DataFrame({
    "valid": [utc("2025-07-01 15:52"), utc("2025-07-01 16:52"), utc("2025-07-01 17:00"),
              utc("2025-07-01 17:52")],
    "metar": ["KATL 011552Z ...", "KATL 011652Z ...", "KATL 011700Z ...", "KATL 011752Z ..."],
})


def test_metar_not_future():
    """The matched METAR time is <= T_pred; a report exactly at T_pred is allowed."""
    found = last_metar_at_or_before(METARS, T_PRED)
    assert found["valid"] == T_PRED


def test_metar_margin_respected():
    """Margin 5 min: cut-off 16:55, the 17:00 report is too recent -> 16:52.
    Margin 10 min: cut-off 16:50, the 16:52 report is too recent too -> 15:52."""
    assert last_metar_at_or_before(METARS, T_PRED, margin_min=5)["valid"] == \
        utc("2025-07-01 16:52")
    found = last_metar_at_or_before(METARS, T_PRED, margin_min=10)
    assert found["valid"] == utc("2025-07-01 15:52")
    assert found["valid"] <= T_PRED - pd.Timedelta(minutes=10)


def test_metar_none_when_all_reports_after():
    assert last_metar_at_or_before(METARS, utc("2025-07-01 15:00")) is None


def test_metar_ignores_file_order():
    shuffled = METARS.iloc[[3, 0, 2, 1]]
    assert last_metar_at_or_before(shuffled, utc("2025-07-01 17:30"))["valid"] == T_PRED


# ---- TAF: latest TAF issued at or before T_pred, groups at the target time -------------------

def taf_rows() -> pd.DataFrame:
    """Three TAFs of one airport: routine 11:20, amendment 16:08, routine 17:39 (after T_pred)."""
    rows = []
    for issued, pid in [("2025-07-01 11:20", "202507011120-KFFC-FTUS42-TAFATL"),
                        ("2025-07-01 16:08", "202507011608-KFFC-FTUS42-TAFATL-AAA"),
                        ("2025-07-01 17:39", "202507011739-KFFC-FTUS42-TAFATL")]:
        rows += [
            (issued, issued, None, "Observation", "23006KT P6SM SCT030", pid),
            (issued, "2025-07-01 18:00", "2025-07-01 22:00", "Probability 30",
             "PROB30 0118/0122 4SM -TSRA BKN040CB", pid),
            (issued, "2025-07-01 22:00", None, "Forecast", "FM012200 23008KT P6SM BKN040", pid),
            # a TEMPO row whose raw text lacks the word TEMPO (seen in the real files)
            (issued, "2025-07-01 23:00", "2025-07-02 03:00", "Temporary",
             "0123/0203 VRB15G30KT 4SM TSRA", pid),
            (issued, "2025-07-02 03:00", None, "Forecast", "FM020300 24006KT P6SM SCT040", pid),
        ]
    df = pd.DataFrame(rows, columns=["valid", "fx_valid", "fx_valid_end", "ftype", "raw",
                                     "product_id"])
    for col in ["valid", "fx_valid", "fx_valid_end"]:
        df[col] = pd.to_datetime(df[col], utc=True)
    return df


def test_taf_not_future():
    """The matched TAF issue time is <= T_pred: the 17:39 TAF is never used at 17:00."""
    taf = latest_taf_at_or_before(taf_rows(), T_PRED)
    assert taf["valid"].max() <= T_PRED
    assert taf["product_id"].nunique() == 1


def test_later_amendment_wins():
    taf = latest_taf_at_or_before(taf_rows(), T_PRED)
    assert taf["product_id"].iloc[0].endswith("-AAA")
    assert taf["valid"].iloc[0] == utc("2025-07-01 16:08")


def test_taf_margin_respected():
    """With a 60-minute margin at 17:00, the 16:08 amendment is too recent: the 11:20 TAF."""
    taf = latest_taf_at_or_before(taf_rows(), T_PRED, margin_min=60)
    assert taf["valid"].iloc[0] == utc("2025-07-01 11:20")


def test_taf_none_when_nothing_issued_before():
    assert latest_taf_at_or_before(taf_rows(), utc("2025-07-01 11:00")) is None


def test_correction_with_same_issue_time_wins():
    rows = taf_rows()
    first = rows[rows["product_id"].str.endswith("AAA")].copy()
    corrected = first.assign(product_id=first["product_id"].str.replace("-AAA", "-CCA"),
                             raw=first["raw"] + " CORRECTED")
    taf = latest_taf_at_or_before(pd.concat([first, corrected]), T_PRED)
    assert taf["product_id"].iloc[0].endswith("-CCA")


def groups_of_amendment() -> pd.DataFrame:
    rows = taf_rows()
    return taf_groups_in_order(rows[rows["product_id"].str.endswith("AAA")])


def test_taf_groups_in_order_periods():
    g = groups_of_amendment()
    base = g[g["is_base"]]
    assert base["until"].tolist() == [utc("2025-07-01 22:00"), utc("2025-07-02 03:00"),
                                      utc("2025-07-02 16:08")]       # last = issue + 24 h
    # the TEMPO row is recognised by its ftype although its text has no "TEMPO"
    assert not g.loc[g["ftype"] == "Temporary", "is_base"].iloc[0]


def test_taf_groups_in_order_refuses_two_tafs():
    with pytest.raises(ValueError):
        taf_groups_in_order(taf_rows())


def test_fm_boundary_belongs_to_new_group():
    g = groups_of_amendment()
    at_fm = taf_groups_at(g, utc("2025-07-01 22:00"))
    assert at_fm.loc[at_fm["is_base"], "raw"].tolist() == ["FM012200 23008KT P6SM BKN040"]
    just_before = taf_groups_at(g, utc("2025-07-01 21:59"))
    assert just_before.loc[just_before["is_base"], "ftype"].tolist() == ["Observation"]


@pytest.mark.parametrize(("target", "inside"), [
    ("2025-07-01 17:59", False), ("2025-07-01 18:00", True),
    ("2025-07-01 21:59", True), ("2025-07-01 22:00", False)])
def test_prob_group_only_inside_its_period(target, inside):
    found = taf_groups_at(groups_of_amendment(), utc(target))
    assert (found["ftype"] == "Probability 30").any() == inside
    assert found["is_base"].sum() == 1          # always exactly one base group when covered


def test_target_beyond_issue_plus_24h_not_covered():
    g = groups_of_amendment()                   # issued 2025-07-01 16:08
    assert not taf_groups_at(g, utc("2025-07-02 16:07")).empty
    assert taf_groups_at(g, utc("2025-07-02 16:08")).empty
    assert taf_groups_at(g, utc("2025-07-03 09:00")).empty


def test_target_before_issue_not_covered():
    assert taf_groups_at(groups_of_amendment(), utc("2025-07-01 16:00")).empty


# ---- radar frames ---------------------------------------------------------------------------

@pytest.mark.parametrize(("t", "margin", "newest"), [
    ("2025-07-01 17:00", 0, "2025-07-01 17:00"),     # minute 00: the image of 17:00 is allowed
    ("2025-07-01 17:00", 10, "2025-07-01 16:00"),    # ... but not with a 10-minute margin
    ("2025-07-01 17:05", 0, "2025-07-01 17:00"),
    ("2025-07-01 17:05", 10, "2025-07-01 16:00"),
    ("2025-07-01 17:59", 0, "2025-07-01 17:00"),
    ("2025-07-01 17:59", 10, "2025-07-01 17:00"),
    ("2025-07-01 00:05", 10, "2025-06-30 23:00"),    # across midnight
])
def test_radar_frames_never_after_t_pred(t, margin, newest):
    hours = radar_frame_hours(utc(t), 3, margin)
    assert hours[-1] == utc(newest)
    assert hours == [utc(newest) - pd.Timedelta(hours=k) for k in (2, 1, 0)]   # oldest first
    assert all(h <= utc(t) - pd.Timedelta(minutes=margin) for h in hours)


def test_crop_key_is_utc_hour():
    assert crop_key("ATL", utc("2025-07-15 20:00")) == "ATL_2025071520"
    # a local time is converted to UTC first (20:00 in Atlanta = 00:00 UTC next day)
    assert crop_key("ATL", pd.Timestamp("2025-07-15 20:00", tz="America/New_York")) == \
        "ATL_2025071600"


def test_latlon_to_pixel_atl():
    wld = [0.005, 0.0, 0.0, -0.005, -126.0, 50.0]          # config radar.expected_wld
    assert latlon_to_pixel(33.6367, -84.428101, wld) == (3273, 8314)


def test_cut_crop_pads_with_255_and_centres():
    img = np.arange(100, dtype=np.uint8).reshape(10, 10)
    crop = cut_crop(img, 5, 5, 4)
    assert crop.tolist() == img[3:7, 3:7].tolist()
    corner = cut_crop(img, 0, 0, 4)                       # half of it sticks out of the image
    assert (corner[:2, :] == 255).all() and (corner[:, :2] == 255).all()
    assert corner[2, 2] == img[0, 0]


def test_no_echo_is_not_missing():
    """0 = clear sky (we know: no storm) -> 0.0.
    255 = outside the image (we know nothing) -> NaN."""
    assert share_at_least(np.zeros((8, 8), dtype=np.uint8)) == 0.0
    assert np.isnan(share_at_least(np.full((8, 8), 255, dtype=np.uint8)))


def test_share_counts_only_pixels_inside_the_image():
    arr = np.zeros((2, 2), dtype=np.uint8)
    arr[0, 0] = 145            # 40.0 dBZ
    arr[0, 1] = 255            # outside: not counted at all
    assert share_at_least(arr, 40) == pytest.approx(100 / 3)


def test_crop_to_dbz_masks_0_and_255():
    dbz = crop_to_dbz(np.array([0, 1, 145, 255], dtype=np.uint8))
    assert np.isnan(dbz[0]) and np.isnan(dbz[3])
    assert dbz[1] == pytest.approx(-32.0) and dbz[2] == pytest.approx(40.0)


# ---- previous leg: what is known at T_pred --------------------------------------------------

def prev_leg(dep: str, arr: str, dep_delay, arr_delay) -> dict:
    return {"sched_dep_utc": utc(dep), "sched_arr_utc": utc(arr),
            "DepDelay": dep_delay, "ArrDelay": arr_delay}


def test_previous_leg_arrived():
    out = previous_leg_status(prev_leg("2025-07-01 14:00", "2025-07-01 16:00", 10.0, 20.0),
                              T_PRED)                    # landed 16:20 <= 17:00
    assert out["status"] == ARRIVED
    assert out["dep_delay_min"] == 10.0 and out["arr_delay_min"] == 20.0
    assert out["actual_arr_utc"] == utc("2025-07-01 16:20")


def test_previous_leg_in_the_air():
    out = previous_leg_status(prev_leg("2025-07-01 16:20", "2025-07-01 18:20", 4.0, 8.0),
                              T_PRED)                    # left 16:24, lands 18:28
    assert out["status"] == IN_THE_AIR
    assert out["dep_delay_min"] == 4.0
    for forbidden in ["arr_delay_min", "actual_arr_utc", "known_min_delay_min"]:
        assert forbidden not in out


def test_previous_leg_late_still_on_ground():
    out = previous_leg_status(prev_leg("2025-07-01 16:30", "2025-07-01 18:00", 45.0, 40.0),
                              T_PRED)                    # due 16:30, really left 17:15
    assert out["status"] == LATE_ON_GROUND
    assert out["known_min_delay_min"] == 30.0           # 17:00 - 16:30: a lower bound
    for forbidden in ["dep_delay_min", "arr_delay_min", "actual_dep_utc", "actual_arr_utc"]:
        assert forbidden not in out


def test_previous_leg_not_due_yet():
    out = previous_leg_status(prev_leg("2025-07-01 17:30", "2025-07-01 18:30", 0.0, -5.0),
                              T_PRED)
    assert out["status"] == NOT_DUE
    assert set(out) == {"status", "sched_dep_utc", "sched_arr_utc"}     # schedule only


def test_previous_leg_early_departure_already_left():
    """Scheduled 17:30, left 10 min early at 17:20: still after 17:00, so "not due yet".
    Scheduled 17:05, left 10 min early at 16:55 (before 17:00): it is "in the air"."""
    later = previous_leg_status(prev_leg("2025-07-01 17:30", "2025-07-01 18:30", -10.0, -5.0),
                                T_PRED)
    assert later["status"] == NOT_DUE
    early = previous_leg_status(prev_leg("2025-07-01 17:05", "2025-07-01 18:05", -10.0, -5.0),
                                T_PRED)
    assert early["status"] == IN_THE_AIR and early["dep_delay_min"] == -10.0


def test_previous_leg_without_delay_data():
    out = previous_leg_status(prev_leg("2025-07-01 15:00", "2025-07-01 16:00", np.nan, np.nan),
                              T_PRED)
    assert out["status"] == NO_DELAY_DATA
    assert "dep_delay_min" not in out and "arr_delay_min" not in out


# ---- link rules (broken-chain rule, docs/project_plan.md section 5) ------------------------------

def leg(origin_id: int, dest_id: int, dep: str, arr: str, cancelled=0, diverted=0) -> dict:
    return {"OriginAirportID": origin_id, "DestAirportID": dest_id, "Cancelled": cancelled,
            "Diverted": diverted, "sched_dep_utc": utc(dep), "sched_arr_utc": utc(arr)}


PREV = leg(1, 2, "2025-07-01 14:00", "2025-07-01 16:00")


def broken(rules: dict) -> list[str]:
    return [name for name, value in rules.items() if value is True and name != "valid"]


def test_valid_link():
    rules = link_rules(PREV, leg(2, 3, "2025-07-01 17:00", "2025-07-01 19:00"), threshold_h=4)
    assert rules["valid"] and broken(rules) == []
    assert rules["ground_h"] == 1.0


def test_link_airport_mismatch():
    rules = link_rules(PREV, leg(9, 3, "2025-07-01 17:00", "2025-07-01 19:00"), threshold_h=4)
    assert broken(rules) == ["airport_mismatch"] and not rules["valid"]
    assert np.isnan(rules["ground_h"])


def test_link_previous_cancelled():
    prev = leg(1, 2, "2025-07-01 14:00", "2025-07-01 16:00", cancelled=1)
    rules = link_rules(prev, leg(2, 3, "2025-07-01 17:00", "2025-07-01 19:00"), threshold_h=4)
    assert broken(rules) == ["prev_cancelled"]


def test_link_previous_diverted():
    prev = leg(1, 2, "2025-07-01 14:00", "2025-07-01 16:00", diverted=1)
    rules = link_rules(prev, leg(2, 3, "2025-07-01 17:00", "2025-07-01 19:00"), threshold_h=4)
    assert broken(rules) == ["prev_diverted"]


def test_link_ground_time_above_threshold():
    rules = link_rules(PREV, leg(2, 3, "2025-07-01 20:01", "2025-07-01 22:00"), threshold_h=4)
    assert broken(rules) == ["ground_too_long"]
    exactly = link_rules(PREV, leg(2, 3, "2025-07-01 20:00", "2025-07-01 22:00"), threshold_h=4)
    assert exactly["valid"]                       # "above the threshold" breaks, equal does not


def test_link_threshold_is_a_parameter():
    rules = link_rules(PREV, leg(2, 3, "2025-07-01 20:30", "2025-07-01 22:00"), threshold_h=5)
    assert rules["valid"]


def test_link_ground_time_too_short_or_overlap():
    short = link_rules(PREV, leg(2, 3, "2025-07-01 16:15", "2025-07-01 18:00"), threshold_h=4)
    overlap = link_rules(PREV, leg(2, 3, "2025-07-01 15:30", "2025-07-01 18:00"), threshold_h=4)
    assert broken(short) == ["ground_too_short"]
    assert broken(overlap) == ["ground_too_short"] and overlap["ground_h"] < 0


def test_link_ground_time_unknown():
    prev = {**PREV, "sched_arr_utc": pd.NaT}
    rules = link_rules(prev, leg(2, 3, "2025-07-01 17:00", "2025-07-01 19:00"), threshold_h=4)
    assert broken(rules) == ["ground_unknown"]


def test_neighbour_legs_across_midnight():
    legs = pd.DataFrame({
        "Tail_Number": ["N1", "N2", "N1", "N1", None],
        "sched_dep_utc": [utc("2025-07-01 22:00"), utc("2025-07-01 10:00"),
                          utc("2025-07-02 01:00"), utc("2025-07-01 08:00"),
                          utc("2025-07-01 09:00")],
        "sched_arr_utc": [utc("2025-07-01 23:30"), utc("2025-07-01 12:00"),
                          utc("2025-07-02 03:00"), utc("2025-07-01 10:00"),
                          utc("2025-07-01 10:00")],
    })
    out = neighbour_legs(legs)
    assert out["prev_idx"].tolist() == [3, pd.NA, 0, pd.NA, pd.NA]
    assert out["next_idx"].tolist() == [2, pd.NA, pd.NA, 0, pd.NA]
