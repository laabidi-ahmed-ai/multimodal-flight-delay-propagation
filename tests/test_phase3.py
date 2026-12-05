"""Tests of the Phase 3 building blocks (docs/project_plan.md section 10, Phase 3):
the METAR / TAF text template, the radar triple builder, the tabular preprocessing fitted on
training rows only, the per-flight unit keys, the TAF "in force" SQL, the masking of missing
slots in the network and the test lock.

Hand-made inputs only: no data_dir file is read (CI can run them).
"""
import math

import numpy as np
import pandas as pd
import pytest
import torch

from src.features import radar_image, weather_text
from src.models import data, neural, units
from src.models.tabular import MISSING, UNSEEN, TabularPrep
from src.transform.silver_io import connect

UTC = "UTC"
# a config whose data_dir does not exist: a TestSetLocked error proves the lock is checked
# before any file is opened
CFG = {"data_dir": "Z:/no/such/folder",
       "split": {"train": ["2024-01-01", "2025-12-31"],
                 "validation": ["2026-01-01", "2026-02-28"],
                 "test": ["2026-03-01", "2026-10-27"]}}


# ---- the text template --------------------------------------------------------------------------

@pytest.mark.parametrize(("group", "words"), [
    ("-TSRA", "light thunderstorm with rain"),
    ("+TSRAGR", "heavy thunderstorm with rain and hail"),
    ("TS", "thunderstorm"),
    ("VCTS", "thunderstorm in the vicinity"),
    ("VCSH", "showers in the vicinity"),
    ("-SHSN", "light snow showers"),
    ("FZRA", "freezing rain"),
    ("-FZDZ", "light freezing drizzle"),
    ("BLSN", "blowing snow"),
    ("FZFG", "freezing fog"),
    ("BR", "mist"),
    ("SN", "snow"),
    ("NSW", "no significant weather"),
])
def test_weather_words(group, words):
    assert weather_text.weather_words(group) == words


@pytest.mark.parametrize("token", ["KATL", "FEW040", "SCT036TCU", "A3002", "10SM", "RMK",
                                   "AUTO", "COR", "TEMPO", "PROB30", "FM011900", "29014G27KT",
                                   "M02/M04", "SKC", "VV002", "$", ""])
def test_not_weather_groups(token):
    assert weather_text.weather_words(token) is None


def test_weather_groups_skip_remarks():
    text = "KORD 011651Z 31012KT 2SM -SN BR OVC008 M02/M04 A2990 RMK AO2 SNB20 RAE15 FZRANO"
    assert weather_text.weather_groups(text) == ["light snow", "mist"]


def test_metar_sentence_snow_report():
    report = {"metar": "KORD 011651Z 31012G22KT 2SM -SN BR OVC008 M02/M04 A2990 RMK AO2",
              "wind_kt": 12.0, "gust_kt": 22.0, "vis_sm": 2.0, "ceiling_ft": 800.0,
              "ts_in_weather": False, "ts_in_remarks": False, "precip": True,
              "is_special": True, "maintenance": False}
    assert weather_text.metar_sentence(report) == (
        "Wind at 12 knots, gusting 22 knots, visibility 2 miles, ceiling 800 feet, "
        "temperature -2 degrees C. Weather: light snow; mist. Special report.")


def test_metar_sentence_none_values_and_flags():
    report = {"metar": "KATL 011652Z 26007KT 10SM SCT036TCU 31/21 A3002 RMK AO2 CB DSNT SE $",
              "wind_kt": 7.0, "gust_kt": float("nan"), "vis_sm": 10.0,
              "ceiling_ft": float("nan"), "ts_in_weather": False, "ts_in_remarks": True,
              "precip": False, "is_special": False, "maintenance": True}
    # NaN gust = no gust (not written); NaN ceiling = no ceiling (written)
    assert weather_text.metar_sentence(report) == (
        "Wind at 7 knots, visibility 10 miles, no ceiling, temperature 31 degrees C. "
        "Thunderstorm mentioned in the remarks. Station needs maintenance.")
    calm = {**report, "wind_kt": 0.0, "ts_in_remarks": False, "maintenance": False}
    assert weather_text.metar_sentence(calm).startswith("Calm wind, visibility 10 miles")


def test_metar_sentence_is_deterministic():
    report = {"metar": "KJFK 011651Z 18010KT 10SM FEW250 25/18 A3001", "wind_kt": 10.0,
              "gust_kt": float("nan"), "vis_sm": 10.0, "ceiling_ft": float("nan"),
              "ts_in_weather": False, "ts_in_remarks": False, "precip": False,
              "is_special": False, "maintenance": False}
    assert {weather_text.metar_sentence(dict(report)) for _ in range(5)} == {
        "Wind at 10 knots, visibility 10 miles, no ceiling, temperature 25 degrees C."}


@pytest.mark.parametrize(("text", "temperature"), [
    ("KMSP 090025Z 02009KT 5SM -RA BR SCT009 OVC041 01/M01 A2957 RMK AO2 T00111006", 1.0),
    ("KORD 011651Z 31012KT 2SM -SN OVC008 M05/M08 A2990", -5.0),
    ("KXYZ 011651Z 00000KT 10SM CLR M02/ A3001", -2.0),             # dew point missing
    ("KXYZ 011651Z 00000KT 1/2SM R03/0600FT FG VV002 A3001 RMK T00111006", None),
])
def test_metar_temperature(text, temperature):
    """The main-body group only: '1/2SM', 'R03/0600FT' and the remarks T-group are not it."""
    assert weather_text.metar_temperature(text) == temperature


def test_taf_sentences_base_and_temporary():
    base = {"is_base": True, "is_tempo": False, "raw": "FM011900 23008KT P6SM BKN040",
            "wind_dir": 230.0, "wind_vrb": False, "wind_kt": 8.0, "gust_kt": float("nan"),
            "vis_sm": 6.0, "vis_plus": True, "ceiling_ft": 4000.0, "ts": False,
            "precip": False, "prob": 100.0}
    prob = {"is_base": False, "is_tempo": False, "raw": "PROB30 0118/0122 4SM -TSRA BR BKN040CB",
            "wind_dir": float("nan"), "wind_vrb": False, "wind_kt": float("nan"),
            "gust_kt": float("nan"), "vis_sm": 4.0, "vis_plus": False, "ceiling_ft": 4000.0,
            "ts": True, "precip": True, "prob": 30.0}
    tempo = {"is_base": False, "is_tempo": True, "raw": "TEMPO 0120/0122 VRB15G30KT",
             "wind_dir": float("nan"), "wind_vrb": True, "wind_kt": 15.0, "gust_kt": 30.0,
             "vis_sm": float("nan"), "vis_plus": False, "ceiling_ft": float("nan"),
             "ts": False, "precip": False, "prob": float("nan")}
    assert weather_text.taf_group_sentence(base) == (
        "Forecast: wind from 230 degrees at 8 knots, visibility more than 6 miles, "
        "ceiling 4,000 feet.")
    assert weather_text.taf_group_sentence(prob) == (
        "30 percent chance: visibility 4 miles, ceiling 4,000 feet, light thunderstorm with "
        "rain; mist.")
    # a TEMPO group says only what it changes (no 'no ceiling': NaN = as in the base group)
    assert weather_text.taf_group_sentence(tempo) == (
        "Temporarily: wind variable at 15 knots, gusting 30 knots.")
    assert weather_text.taf_sentence([base, prob]).startswith("Forecast: ")
    assert weather_text.taf_raw([base, prob]) == ("FM011900 23008KT P6SM BKN040 PROB30 "
                                                  "0118/0122 4SM -TSRA BR BKN040CB")


# ---- the radar triple builder -------------------------------------------------------------------

def test_lag_keys_oldest_first_across_midnight():
    assert radar_image.lag_keys("ATL_2025071520") == ["ATL_2025071518", "ATL_2025071519",
                                                      "ATL_2025071520"]
    assert radar_image.lag_keys("SEA_2026010101") == ["SEA_2025123123", "SEA_2026010100",
                                                      "SEA_2026010101"]


def test_crop_dbz_mask_cap_and_no_echo():
    crop = np.array([[0, 1, 65], [145, 250, 255]], dtype=np.uint8)
    dbz = radar_image.crop_dbz(crop)
    assert dbz[0, 0] == -32.5            # no echo: clear sky, below the weakest echo (-32.0)
    assert dbz[0, 1] == -32.0 and dbz[0, 2] == 0.0 and dbz[1, 0] == 40.0
    assert dbz[1, 1] == 75.0             # 92.5 dBZ capped at 75
    assert math.isnan(dbz[1, 2])         # 255 = outside the image = missing, never clear sky


def test_block_mean_ignores_masked_pixels():
    dbz = np.array([[10, 20, 30, 0, 0, 0],
                    [np.nan, 40, 50, 0, 0, 0],
                    [0, 0, 0, 0, 0, 0],
                    [np.nan] * 6, [np.nan] * 6, [np.nan] * 6], dtype=np.float32)
    out = radar_image.block_mean(dbz, out_px=2)
    assert out[0, 0] == pytest.approx(150 / 8)     # 8 pixels inside, 1 masked
    assert out[0, 1] == 0.0
    assert np.isnan(out[1]).all()                  # whole blocks outside stay masked
    with pytest.raises(ValueError):
        radar_image.block_mean(np.zeros((5, 5), dtype=np.float32), out_px=2)


def test_triple_image_frame_order_and_shape():
    crops = [np.full((384, 384), v, dtype=np.uint8) for v in (65, 105, 145)]   # 0 / 20 / 40
    frames = radar_image.triple_image(crops)
    assert frames.shape == (3, 128, 128)
    assert [float(frames[c, 64, 64]) for c in range(3)] == [0.0, 20.0, 40.0]   # oldest first
    with pytest.raises(ValueError):
        radar_image.triple_image(crops[:2])


def test_bytes_round_trip_and_normalise():
    frames = np.array([[-32.5, 0.0, 40.25, 75.0, np.nan]], dtype=np.float32)
    back = radar_image.from_bytes(radar_image.to_bytes(frames))
    assert np.allclose(back[0, :4], frames[0, :4], atol=0.25)       # 0.5 dBZ steps
    assert np.isnan(back[0, 4])
    mean, std = radar_image.fit_scale(np.array([0.0, 10.0, np.nan]))
    assert (mean, std) == (5.0, 5.0)
    out, n_masked = radar_image.normalise(back, mean, std)
    assert n_masked == 1 and out[0, 4] == 0.0       # masked pixel = the training mean
    assert out[0, 1] == pytest.approx(-1.0)


def test_radar_side_used_only_if_all_frames_ok():
    assert radar_image.usable_side(["ok", "ok", "ok"])
    assert not radar_image.usable_side(["ok", "published after T_pred", "ok"])
    assert not radar_image.usable_side(["ok", "ok", None])


# ---- tabular preprocessing: fitted on training rows only ----------------------------------------

def _tab_rows(n, seed, dest_levels):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "x_month": rng.integers(1, 13, n).astype("float32"),
        "x_prev_dep_delay": np.where(rng.random(n) < 0.3, np.nan, rng.normal(5, 20, n)),
        "x_o_metar_gust_kt": np.where(rng.random(n) < 0.8, np.nan, rng.integers(15, 40, n)),
        "x_o_metar_ceiling_ft": np.where(rng.random(n) < 0.5, np.nan,
                                         rng.integers(5, 250, n) * 100.0),
        "x_dest": pd.Categorical(rng.choice(dest_levels, n)),
        "x_o_taf_kind": pd.Categorical(np.where(rng.random(n) < 0.2, None, "routine")),
    })


FEATS = ["x_month", "x_prev_dep_delay", "x_o_metar_gust_kt", "x_o_metar_ceiling_ft",
         "x_dest", "x_o_taf_kind"]


def test_tabular_prep_is_fitted_on_train_only():
    train = _tab_rows(2000, 1, ["BOS", "MIA", "SFO"])
    valid = _tab_rows(500, 2, ["BOS", "ZZZ"])           # ZZZ never seen in training
    prep = TabularPrep.fit(train, FEATS)
    again = TabularPrep.fit(train, FEATS)
    valid_big = valid.copy()
    valid_big["x_prev_dep_delay"] = 5000.0              # extreme values in validation only
    prep.numbers(valid_big)
    assert prep.to_dict() == again.to_dict()            # applying never refits
    # every fitted value comes from the training rows
    given = train["x_prev_dep_delay"].dropna()
    assert prep.fill["x_prev_dep_delay"] == pytest.approx(float(np.median(given)))
    assert prep.fill["x_o_metar_gust_kt"] == 0.0                       # no gust
    assert prep.fill["x_o_metar_ceiling_ft"] == train["x_o_metar_ceiling_ft"].max()
    assert prep.levels["x_dest"] == ["BOS", "MIA", "SFO"]
    assert prep.reported == ["x_o_metar_gust_kt", "x_o_metar_ceiling_ft"]
    assert prep.missing == ["x_prev_dep_delay"]          # x_month is never missing (Gold spec)
    # a validation value beyond the training range is clipped to it
    x = prep.numbers(valid_big)
    j = prep.numeric.index("x_prev_dep_delay")
    high = (prep.clip["x_prev_dep_delay"][1] - prep.mean["x_prev_dep_delay"]) \
        / prep.std["x_prev_dep_delay"]
    assert np.allclose(x[:, j], high)


def test_tabular_flags_and_codes():
    train = _tab_rows(2000, 1, ["BOS", "MIA", "SFO"])
    prep = TabularPrep.fit(train, FEATS)
    rows = pd.DataFrame({
        "x_month": [1.0, 2.0, 3.0], "x_prev_dep_delay": [np.nan, 10.0, 0.0],
        "x_o_metar_gust_kt": [np.nan, 25.0, np.nan],
        "x_o_metar_ceiling_ft": [np.nan, 800.0, 1200.0],
        "x_dest": pd.Categorical(["BOS", "ZZZ", None]),
        "x_o_taf_kind": pd.Categorical([None, "routine", "routine"])})
    x = pd.DataFrame(prep.numbers(rows), columns=prep.numeric_names)
    assert x["x_o_metar_gust_kt__reported"].tolist() == [0.0, 1.0, 0.0]
    assert x["x_o_metar_ceiling_ft__reported"].tolist() == [0.0, 1.0, 1.0]
    assert x["x_prev_dep_delay__missing"].tolist() == [1.0, 0.0, 0.0]
    codes = prep.codes(rows)
    dest = prep.categorical.index("x_dest")
    assert codes[:, dest].tolist() == [2, UNSEEN, MISSING]          # BOS = first level
    assert prep.cardinalities[dest] == 2 + 3
    restored = TabularPrep.from_dict(prep.to_dict())
    assert np.array_equal(restored.numbers(rows), prep.numbers(rows))


def test_tabular_prep_refuses_forbidden_inputs():
    train = _tab_rows(10, 1, ["BOS"])
    train["y_dep_delay"] = 1.0
    with pytest.raises(ValueError, match="may not be a model input"):
        TabularPrep.fit(train, [*FEATS, "y_dep_delay"])


# ---- per-flight unit keys -----------------------------------------------------------------------

def _gold_rows():
    t = pd.Timestamp("2025-07-01 17:00", tz=UTC)
    base = {"id_split": "train", "id_date": pd.Timestamp("2025-07-01"),
            "id_origin_airport_id": np.float32(10397), "id_dest_airport_id": np.float32(13198),
            "id_sched_dep_utc": t + pd.Timedelta(hours=2),
            "id_sched_arr_utc": t + pd.Timedelta(hours=4),
            "ts_o_metar": pd.Timestamp("2025-07-01 15:52", tz=UTC),
            "ts_d_metar": pd.Timestamp("2025-07-01 16:00", tz=UTC),
            "aux_o_metar_status": "ok", "aux_d_metar_status": "ok",
            "aux_o_taf_status": "ok", "aux_d_taf_status": "no_taf_station",
            "aux_o_taf_product_id": "202507011608-KFFC-FTUS42-TAFATL-AAC",
            "aux_d_taf_product_id": None}
    for side, airport in (("o", "ATL"), ("d", "MCI")):
        for lag in (2, 1, 0):
            base[f"id_{side}_crop_key_lag{lag}"] = f"{airport}_20250701{17 - lag:02d}"
            base[f"aux_{side}_radar_status_lag{lag}"] = "ok"
    first = dict(base, id_flight_key="WN418")
    second = dict(base, id_flight_key="X2", aux_d_metar_status="no_report", ts_d_metar=pd.NaT,
                  aux_d_radar_status_lag1="published after T_pred")
    return pd.DataFrame([first, second])


def test_flight_slots_keys_and_masks():
    slots = units.flight_slots(_gold_rows(), {10397: "ATL", 13198: "MCI"})
    first, second = slots.iloc[0], slots.iloc[1]
    assert first["o_metar"] == "ATL|202507011552" and first["d_metar"] == "MCI|202507011600"
    assert first["o_taf_station"] == "ATL" and first["o_taf_target"] == pd.Timestamp(
        "2025-07-01 19:00", tz=UTC)
    assert pd.isna(first["d_taf_station"])                    # no TAF station -> masked
    assert first["o_radar"] == "ATL_2025070117" and first["d_radar"] == "MCI_2025070117"
    assert pd.isna(second["d_metar"])                         # no report -> masked
    assert pd.isna(second["d_radar"])                         # one frame not ok -> masked
    assert second["o_radar"] == "ATL_2025070117"


def test_flight_slots_refuse_inconsistent_inputs():
    rows = _gold_rows()
    rows.loc[0, "id_o_crop_key_lag1"] = "ATL_2025070114"      # not lag0 - 1 h
    with pytest.raises(ValueError, match="lag1"):
        units.flight_slots(rows, {10397: "ATL", 13198: "MCI"})
    rows = _gold_rows()
    rows.loc[0, "ts_o_metar"] = pd.NaT                        # status ok without a time
    with pytest.raises(ValueError, match="ts_o_metar"):
        units.flight_slots(rows, {10397: "ATL", 13198: "MCI"})


# ---- TAF groups in force (sql/phase3/taf_units.sql) ---------------------------------------------

def _taf_groups():
    t0 = pd.Timestamp("2025-07-01 11:20", tz=UTC)

    def group(row, ftype, raw, start, end, **kw):
        return {"station": "ATL", "product_id": "P1", "file_row": row, "ftype": ftype,
                "is_base": ftype in ("Observation", "Forecast"), "raw": raw,
                "g_from": start, "g_until": end, "beyond_horizon": False, "period_bad": False,
                "wind_dir": 230.0, "wind_vrb": False, "wind_kt": 8.0, "gust_kt": np.nan,
                "vis_sm": 6.0, "vis_plus": True, "ceiling_ft": np.nan, "ts": False,
                "precip": False, "prob": 100.0, "is_tempo": False, **kw}

    h, m = pd.Timedelta(hours=1), pd.Timedelta(minutes=1)
    return pd.DataFrame([
        group(0, "Observation", "23008KT P6SM SCT040", t0, t0 + 6 * h + 40 * m),   # -> 18:00
        group(1, "Probability 30", "PROB30 0116/0119 4SM -TSRA", t0 + 4 * h + 40 * m,
              t0 + 7 * h + 40 * m, prob=30.0, ts=True, precip=True, wind_dir=np.nan,
              wind_kt=np.nan, vis_plus=False),                                  # 16:00-19:00
        group(2, "Forecast", "FM011800 27010KT P6SM BKN050", t0 + 6 * h + 40 * m, t0 + 24 * h),
        group(3, "Temporary", "TEMPO 0120/0122 VRB15G30KT", t0 + 8 * h + 40 * m, None,  # no end
              is_tempo=True, prob=np.nan),
    ])


def test_taf_units_in_force_rule_and_sharing():
    targets = pd.DataFrame({"station": "ATL", "product_id": "P1",
                            "target": pd.to_datetime(["2025-07-01 15:00", "2025-07-01 16:30",
                                                      "2025-07-01 17:30", "2025-07-01 18:00",
                                                      "2025-07-01 21:00"], utc=True)})
    mapping, table = units.taf_units(connect(), targets, _taf_groups())
    keys = dict(zip(mapping["target"].dt.strftime("%H:%M"), mapping["unit_key"], strict=True))
    assert keys["15:00"] == "ATL|P1|0"                  # base only
    assert keys["16:30"] == keys["17:30"] == "ATL|P1|0.1"   # base + PROB30: one shared unit
    assert keys["18:00"] == "ATL|P1|1.2"                # FM 18:00 belongs to the NEW group
    assert keys["21:00"] == "ATL|P1|2"                  # TEMPO without an end never matches
    shared = table.set_index("unit_key").loc["ATL|P1|0.1"]
    assert shared["raw"] == "23008KT P6SM SCT040 PROB30 0116/0119 4SM -TSRA"   # base first
    assert shared["decoded"].startswith("Forecast: ") and "30 percent chance" in \
        shared["decoded"]
    assert table["unit_key"].is_unique


def test_taf_units_refuse_target_without_base_group():
    targets = pd.DataFrame({"station": ["ATL"], "product_id": ["P1"],
                            "target": pd.to_datetime(["2025-07-03 15:00"], utc=True)})
    with pytest.raises(ValueError, match="base group"):
        units.taf_units(connect(), targets, _taf_groups())


def test_cache_keys_unique():
    keys = [units.metar_key("ATL", pd.Timestamp("2025-07-01 15:52", tz=UTC)),
            units.metar_key("ATL", pd.Timestamp("2025-07-01 16:52", tz=UTC)),
            units.metar_key("MCI", pd.Timestamp("2025-07-01 15:52", tz=UTC))]
    assert len(set(keys)) == 3
    assert units.text_sha("Wind at 7 knots.") == units.text_sha("Wind at 7 knots.")
    assert units.text_sha("Wind at 7 knots.") != units.text_sha("Wind at 8 knots.")


# ---- the network: masked slots, shapes ----------------------------------------------------------

def test_masked_slot_never_changes_the_output():
    dev = torch.device("cpu")
    tables = neural.Tables({"metar": np.random.default_rng(0).normal(
        size=(5, 8)).astype("float32")}, dev)
    arrays = neural.Arrays(y_delay=np.zeros(3, "float32"), y_late=np.zeros(3, "float32"),
                           slot_index=np.array([[0, -1], [1, 2], [-1, -1]]),
                           slot_table=["metar", "metar"])
    net = neural.UnimodalNet(slot_dims=[8, 8]).eval()
    before = neural.predict(net, arrays, tables, dev)
    tables.tensors["metar"][0] = 1000.0          # row 0 = the clamped index of every mask
    after = neural.predict(net, arrays, tables, dev)
    assert np.allclose(before[0][2], after[0][2]) and np.allclose(before[1][2], after[1][2])
    assert not np.allclose(before[0][0], after[0][0])     # row 0 is used by flight 0


def test_network_trains_and_returns_embeddings():
    rng = np.random.default_rng(0)
    n = 512
    x = rng.normal(size=(n, 4)).astype("float32")
    y = (10 * x[:, 0]).astype("float32")
    arrays = neural.Arrays(y_delay=y, y_late=(y >= 15).astype("float32"), numbers=x,
                           codes=rng.integers(0, 4, (n, 1)))
    net = neural.UnimodalNet(n_numbers=4, cardinalities=[4], hidden=(16,))
    fitted = neural.fit(net, arrays, arrays, None, torch.device("cpu"), mae_scale=8.0,
                        batch_size=128, max_epochs=3, log=lambda _: None)
    minutes, prob, emb = neural.predict(fitted.net, arrays, None, torch.device("cpu"),
                                        embeddings=True)
    assert minutes.shape == prob.shape == (n,) and emb.shape == (n, neural.EMB_DIM)
    assert 1 <= fitted.best_epoch <= fitted.epochs <= 3
    assert ((prob > 0) & (prob < 1)).all()


# ---- the test lock ------------------------------------------------------------------------------

def test_units_never_read_a_test_month():
    with pytest.raises(data.TestSetLocked):
        units.build_units(CFG, "2026-02", "2026-03", log=lambda _: None)


# ---- the real unit files (skipped without them) -------------------------------------------------

def _units_or_skip():
    from src.ingest.utils import load_config

    cfg = load_config()
    folder = units.units_dir(cfg)
    if not (folder / "flight_units.parquet").exists():
        pytest.skip("no Phase 3 unit files under data_dir")
    return cfg, folder


@pytest.mark.data
def test_unit_files_have_no_test_month_and_unique_keys():
    cfg, folder = _units_or_skip()
    flights = pd.read_parquet(folder / "flight_units.parquet")
    assert set(flights["id_split"]) <= {"train", "validation"}      # never a test flight
    assert flights["id_flight_key"].is_unique
    for name, slots in (("metar", ["o_metar", "d_metar"]), ("taf", ["o_taf", "d_taf"]),
                        ("radar", ["o_radar", "d_radar"])):
        table = pd.read_parquet(folder / f"{name}_units.parquet")
        assert table["unit_key"].is_unique, name                     # cache keys unique
        used = pd.unique(flights[slots].to_numpy().ravel())
        used = used[pd.notna(used)]
        assert pd.Index(used).isin(table["unit_key"]).all(), name    # every unit exists
    last_validation_day = data.split_window(cfg, "validation")[1].tz_localize(UTC)
    radar = pd.read_parquet(folder / "radar_units.parquet")
    assert radar["hour_utc"].max() < last_validation_day + pd.Timedelta(days=2)


# ---- radar files: day reader and the training-only scale (fake files in a temp folder) ----------

def _fake_radar_files(tmp_path):
    """Two day files: SEA 2026-01-01 00:00 needs 2025-12-31 22:00 / 23:00 (previous day)."""
    cfg = {"data_dir": str(tmp_path), "phase3_dir": str(tmp_path / "phase3")}
    days = {"20251231": {"SEA_2025123122": 65, "SEA_2025123123": 105},   # 0 / 20 dBZ
            "20260101": {"SEA_2026010100": 145, "ATL_2026010110": 245,  # 40 / 90 -> 75 dBZ
                         "ATL_2026010109": 245, "ATL_2026010108": 245}}
    for day, crops in days.items():
        folder = tmp_path / "raw" / "radar_crops" / day[:4] / day[4:6]
        folder.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(folder / f"{day}.npz", **{k: np.full((384, 384), v, np.uint8)
                                                      for k, v in crops.items()})
    return cfg


def test_read_day_triples_frame_order_across_midnight(tmp_path):
    from src.models import embed

    cfg = _fake_radar_files(tmp_path)
    stored = embed.read_day_triples(cfg, pd.Timestamp("2026-01-01"), ["SEA_2026010100"])
    frames = radar_image.from_bytes(stored)
    assert stored.shape == (1, 3, 128, 128)
    assert [float(frames[0, c, 5, 5]) for c in range(3)] == [0.0, 20.0, 40.0]   # oldest first


def test_radar_scale_uses_training_units_only(tmp_path):
    from src.models import embed

    cfg = _fake_radar_files(tmp_path)
    folder = units.units_dir(cfg)
    folder.mkdir(parents=True)
    pd.DataFrame({"unit_key": ["SEA_2026010100", "ATL_2026010110"],
                  "in_train": [True, False], "in_validation": [False, True],
                  "airport": ["SEA", "ATL"],
                  "hour_utc": pd.to_datetime(["2026-01-01 00:00", "2026-01-01 10:00"], utc=True)
                  }).to_parquet(folder / "radar_units.parquet")
    scale = embed.radar_scale(cfg, log=lambda _: None)
    # only the SEA training unit (frames 0 / 20 / 40 dBZ): mean 20; the validation unit
    # (75 dBZ everywhere) would pull it up
    assert scale["mean_dbz"] == pytest.approx(20.0, abs=0.01)
    assert scale["units"] == 1 and scale["from"] == "training units only"


# ---- the small CNN of the summer runs and the encoder window check ------------------------------

def _sample_flights():
    """Flight units of 4 training months and 1 validation month, every flight with radar."""
    keys = [f"{m}-15|AA|{i}|ATL|JFK|0800" for m in ("2025-04", "2025-05", "2025-06", "2025-07")
            for i in range(50)] + [f"2026-01-15|AA|{i}|ATL|JFK|0800" for i in range(50)]
    return pd.DataFrame({"id_flight_key": keys,
                         "id_split": ["train"] * 200 + ["validation"] * 50,
                         "o_radar": "ATL_2025041512", "d_radar": None})


def test_summer_sample_never_picks_a_summer_flight():
    from src.models import radar_cnn

    picked = radar_cnn.pick_flights(_sample_flights(), {"train": 80, "validation": 10},
                                    train_end="2025-05")
    train_months = radar_cnn.flight_month(picked.loc[picked["id_split"].eq("train"),
                                                     "id_flight_key"])
    assert len(picked) == 90 and train_months.max() == "2025-05"
    everything = radar_cnn.pick_flights(_sample_flights(), {"train": 200, "validation": 10})
    assert set(radar_cnn.flight_month(everything["id_flight_key"])) >= {"2025-06", "2025-07"}
    # same size and seed -> the same validation flights in both samples
    assert picked.loc[picked["id_split"].eq("validation"), "id_flight_key"].tolist() == \
        everything.loc[everything["id_split"].eq("validation"), "id_flight_key"].tolist()
    assert radar_cnn.VARIANTS["small_cnn_summer"] == {"train_end": "2025-05",
                                                      "epochs_from": "small_cnn"}


def test_encoder_window_check():
    from src.models import radar_cnn

    flights = _sample_flights()
    seen = pd.DataFrame({"id_flight_key": flights["id_flight_key"],
                         "role": np.where(flights["id_split"].eq("train"), "train", "stopping")})
    summer, validation = ("2025-06", "2025-08"), ("2026-01", "2026-02")
    with pytest.raises(radar_cnn.EncoderLeak, match="learned from 100 flights"):
        radar_cnn.check_encoder_window(seen, "small_cnn", summer, on_validation=False)
    # early stopping on validation flights is allowed on validation (rule of every model)...
    ok = radar_cnn.check_encoder_window(seen, "small_cnn", validation, on_validation=True)
    assert ok["training_flights_in_window"] == 0 and ok["early_stopping_flights_in_window"] == 50
    assert ok["training_months"] == ["2025-04", "2025-07"]
    # ...never on another evaluation window
    stopping_in_summer = seen.assign(role=np.where(radar_cnn.flight_month(
        seen["id_flight_key"]).eq("2025-07"), "stopping", "reported"))
    with pytest.raises(radar_cnn.EncoderLeak, match="chose its number of epochs"):
        radar_cnn.check_encoder_window(stopping_in_summer, "x", summer, on_validation=False)
    # the summer twin learned only from months before the window
    twin = seen[radar_cnn.flight_month(seen["id_flight_key"]) <= "2025-05"]
    assert radar_cnn.check_encoder_window(twin, "small_cnn_summer", summer,
                                          False)["training_flights_in_window"] == 0
    # frozen pretrained encoders learned from no flight
    nothing = radar_cnn.encoder_training_flights(CFG, "resnet18")
    assert nothing.empty
    assert radar_cnn.check_encoder_window(nothing, "resnet18", summer,
                                          False)["training_months"] == []


def test_encoder_sample_roles(tmp_path):
    from src.models import radar_cnn

    cfg = {"data_dir": str(tmp_path), "phase3_dir": str(tmp_path / "phase3")}
    for variant in radar_cnn.VARIANTS:
        folder = radar_cnn.sample_dir(cfg, variant)
        folder.mkdir(parents=True)
        _sample_flights()[["id_flight_key", "id_split"]].to_parquet(folder / "flights.parquet")
    main = radar_cnn.encoder_training_flights(cfg, "small_cnn")
    assert main["role"].value_counts().to_dict() == {"train": 200, "stopping": 50}
    summer = radar_cnn.encoder_training_flights(cfg, "small_cnn_summer")
    assert summer["role"].value_counts().to_dict() == {"train": 200}    # validation: reported


def test_summer_only_encoder_and_settings_twin():
    from src.models import train_unimodal as tu

    cfg = {**CFG, "phase3_dir": "Z:/no/such/folder"}
    with pytest.raises(ValueError, match="summer runs only"):
        tu.encoder_check(cfg, "radar", "small_cnn_summer", ("2026-01", "2026-02"), True)
    assert tu.encoder_check(cfg, "tabular", None, ("2026-01", "2026-02"), True) is None
    text = tu.encoder_check(cfg, "text", None, ("2025-06", "2025-08"), False)
    assert text["training_flights"] == 0              # MiniLM: pretrained, no flight
    reused = {"kind": "radar", "representation": None, "encoder": "small_cnn"}
    assert tu.same_model(reused, "radar", None, "small_cnn_summer")
    assert tu.same_model(reused, "radar", None, "small_cnn")
    assert not tu.same_model(reused, "radar", None, "resnet18")


def _cmp(mae_low, mae_high, days=92):
    return {"mae_diff": (mae_low + mae_high) / 2, "mae_interval": (mae_low, mae_high),
            "auc_diff": 0.0, "auc_interval": (-0.001, 0.001), "days": days}


RULE_TEXT = ("## 2026-11-29 · Rule for the Phase 3 encoder choice\n- The challenger replaces the "
             "default only if the MAE interval is entirely below 0 on the summer window AND the "
             "same difference on validation is not entirely above 0.")


@pytest.mark.parametrize(("summer", "validation", "replaces"), [
    ((-0.30, -0.10), (-0.05, +0.04), True),     # better in summer, no harm on validation
    ((-0.30, -0.10), (+0.01, +0.20), False),    # better in summer, harm on validation
    ((-0.30, +0.02), (-0.40, -0.20), False),    # summer within luck: validation never decides
    ((+0.10, +0.30), (-0.05, +0.04), False),    # worse in summer
])
def test_encoder_rule_applied_by_code(summer, validation, replaces):
    from src.models import report_phase3 as r3

    assert r3.encoder_decision(_cmp(*summer), _cmp(*validation, days=59)) is replaces
    comparisons = {choice: {"summer": _cmp(*summer), "validation": _cmp(*validation, days=59)}
                   for choice, *_ in r3.ENCODER_CHOICES}
    lines = r3.apply_encoder_rule(comparisons, RULE_TEXT)
    assert lines.count("small CNN replaces ResNet18." if replaces else "ResNet18 stays") == 1
    assert lines.count("raw text replaces" if replaces else "decoded sentences stays") == 1


def test_encoder_rule_text_must_match_the_code():
    from src.models import report_phase3 as r3

    comparisons = {choice: {"summer": _cmp(-0.3, -0.1), "validation": _cmp(-0.1, 0.1, 59)}
                   for choice, *_ in r3.ENCODER_CHOICES}
    with pytest.raises(ValueError, match="does not say"):
        r3.apply_encoder_rule(comparisons, RULE_TEXT.replace("summer window", "winter"))


# ---- the addendum: raw text without station id and times (raw stripped) -------------------------

@pytest.mark.parametrize(("raw", "stripped"), [
    ("KCVG 062006Z 26005KT 5SM -DZ BR FEW008 RMK AO2 T01940189",
     "26005KT 5SM -DZ BR FEW008 RMK AO2 T01940189"),
    ("SPECI KABI 212101Z 00000KT 10SM -RA", "SPECI 00000KT 10SM -RA"),      # kind word kept
    ("KJFK 011651Z COR 18010KT 10SM", "COR 18010KT 10SM"),
    ("PHNL 011653Z 06012KT 10SM", "06012KT 10SM"),
    # remarks are kept, so a remark can still hold a time
    ("KATL 011652Z 27015G28KT 1SM +TSRA RMK PK WND 28045/1948 TSB46",
     "27015G28KT 1SM +TSRA RMK PK WND 28045/1948 TSB46"),
])
def test_strip_metar(raw, stripped):
    assert weather_text.strip_metar(raw) == stripped
    assert weather_text.strip_metar(pd.Series([raw])).tolist() == [stripped]


@pytest.mark.parametrize(("raw", "stripped"), [
    ("FM090300 19004KT 3SM SHRA SCT015 BKN035 PROB30 0903/0907 2SM -TSRA BR BKN006 OVC015CB",
     "FM 19004KT 3SM SHRA SCT015 BKN035 PROB30 2SM -TSRA BR BKN006 OVC015CB"),
    ("15009KT P6SM FEW080 SCT150 TEMPO 1900/1902 35008KT",
     "15009KT P6SM FEW080 SCT150 TEMPO 35008KT"),
    ("VRB06KT P6SM SCT150", "VRB06KT P6SM SCT150"),                         # nothing to strip
])
def test_strip_taf(raw, stripped):
    assert weather_text.strip_taf(raw) == stripped
    assert weather_text.raw_stripped(pd.Series([raw]), "taf").tolist() == [stripped]


def test_raw_stripped_unit_texts(tmp_path):
    from src.models import embed

    cfg = {"data_dir": str(tmp_path), "phase3_dir": str(tmp_path / "phase3")}
    folder = units.units_dir(cfg)
    folder.mkdir(parents=True)
    pd.DataFrame({"unit_key": ["ATL|202507011652", "ATL|202507011752"],
                  "raw": ["KATL 011652Z 27015KT 10SM", "KATL 011752Z 27015KT 10SM"],
                  "decoded": ["Wind at 15 knots.", "Wind at 15 knots."]}
                 ).to_parquet(folder / "metar_units.parquet")
    texts = embed.unit_texts(cfg, "metar", "raw_stripped")
    assert texts["text"].tolist() == ["27015KT 10SM", "27015KT 10SM"]
    assert len(embed.unique_texts(texts["text"])) == 1        # same weather -> embedded once
    assert embed.unit_texts(cfg, "metar", "raw")["text"].iloc[0].startswith("KATL 011652Z")
    with pytest.raises(ValueError, match="unknown text form"):
        embed.unit_texts(cfg, "metar", "stripped")


def test_no_weather_lookup_smoothing_and_unseen_groups():
    from src.models import rules

    train = pd.DataFrame({"x_origin": ["ATL"] * 4 + ["JFK"] * 6,
                          "x_dep_hour_local": [8] * 4 + [18] * 6,
                          "y_dep_delay": [0.0, 10, 20, 30, 50, 60, 70, 80, 90, 100],
                          "y_dep_del15": [0.0, 0, 1, 1, 1, 1, 1, 1, 1, 1]})
    lookup = rules.fit_lookup(train, ["x_origin", "x_dep_hour_local"], m=2)
    assert lookup["overall_rate"] == pytest.approx(0.8)
    assert lookup["overall_median"] == pytest.approx(55.0)
    rows = pd.DataFrame({"x_origin": ["JFK", "ATL", "LAX"], "x_dep_hour_local": [18, 8, 8]})
    minutes, rate = rules.predict_lookup(lookup, rows)
    # ATL 08: n 4, 2 late, median 15 -> rate (2 + 2 x 0.8) / 6, minutes (4 x 15 + 2 x 55) / 6
    assert rate[1] == pytest.approx(3.6 / 6) and minutes[1] == pytest.approx(170 / 6)
    assert rate[0] == pytest.approx((6 + 1.6) / 8)                  # rows keep their order
    assert (rate[2], minutes[2]) == (pytest.approx(0.8), pytest.approx(55.0))   # unseen group


def test_addendum_rule_needs_its_candidates_written():
    from src.models import report_phase3 as r3

    comparisons = {choice: {"summer": _cmp(-0.3, -0.1), "validation": _cmp(-0.1, 0.1, 59)}
                   for choice, *_ in r3.ADDENDUM_CHOICES}
    with pytest.raises(ValueError, match="raw stripped"):
        r3.apply_encoder_rule(comparisons, RULE_TEXT, r3.ADDENDUM_CHOICES)
    addendum = RULE_TEXT + " Addendum: raw stripped replaces the decoded sentence only if ..."
    lines = r3.apply_encoder_rule(comparisons, addendum, r3.ADDENDUM_CHOICES)
    assert "raw stripped replaces decoded sentences." in lines


ADDENDUM2_TEXT = (RULE_TEXT + " Addendum 2: EfficientNet-B0 and ConvNeXt-Tiny each replace "
                  "ResNet18 only under the same rule; if more than one passes, the one with the "
                  "lowest summer-window MAE is used.")


@pytest.mark.parametrize(("summers", "expected"), [
    # small CNN, EfficientNet-B0, ConvNeXt-Tiny (summer intervals; validation never harmful)
    (((+0.01, +0.13), (+0.05, +0.20), (+0.02, +0.30)), "ResNet18 (none of"),
    (((+0.01, +0.13), (-0.30, -0.10), (+0.02, +0.30)), "EfficientNet-B0 (1 of 3"),
    (((+0.01, +0.13), (-0.30, -0.10), (-0.50, -0.20)), "ConvNeXt-Tiny (2 of 3"),   # lowest MAE
    (((-0.90, -0.70), (-0.30, -0.10), (-0.50, -0.20)), "small CNN (3 of 3"),
])
def test_image_encoder_used_lowest_summer_mae(summers, expected):
    from src.models import report_phase3 as r3

    comparisons = {choice[0]: {"summer": _cmp(*s), "validation": _cmp(-0.05, 0.05, 59)}
                   for choice, s in zip(r3.IMAGE_CHALLENGERS, summers, strict=True)}
    assert r3.image_encoder_used(comparisons, ADDENDUM2_TEXT).startswith(
        f"Image encoder used in the fusion: {expected}")
    # a challenger blocked by validation harm never wins, even with the lowest summer MAE
    harmed = {**comparisons, r3.IMAGE_CHALLENGERS[2][0]: {"summer": _cmp(-0.9, -0.8),
                                                          "validation": _cmp(+0.01, 0.2, 59)}}
    assert not r3.image_encoder_used(harmed, ADDENDUM2_TEXT).startswith(
        "Image encoder used in the fusion: ConvNeXt-Tiny")


def test_addendum2_rule_must_name_the_encoders_and_the_tie_rule():
    from src.models import report_phase3 as r3

    comparisons = {choice[0]: {"summer": _cmp(-0.3, -0.1), "validation": _cmp(-0.1, 0.1, 59)}
                   for choice in r3.IMAGE_CHALLENGERS}
    with pytest.raises(ValueError, match="efficientnet"):
        r3.apply_encoder_rule(comparisons, RULE_TEXT, r3.ADDENDUM2_CHOICES)
    with pytest.raises(ValueError, match="lowest summer"):
        r3.image_encoder_used(comparisons, RULE_TEXT)
    lines = r3.apply_encoder_rule(comparisons, ADDENDUM2_TEXT, r3.ADDENDUM2_CHOICES)
    assert lines.count("replaces ResNet18.") == 2
    from src.models import embed

    assert embed.RADAR_DIMS["efficientnet_b0"] == 1280 and embed.RADAR_DIMS["convnext_tiny"] == 768
