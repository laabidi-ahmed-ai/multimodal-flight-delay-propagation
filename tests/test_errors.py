"""Tests of Phase 4 part 4: the error analysis on the test months (src/models/report_errors.py):
it never writes, its groups put every flight in exactly one group, the worst-flight selection
is reproducible, the reasons follow their written order, the intervals are the ones of
notebook 06.

Hand-made inputs only, except the tests marked data (they read the real results and skip when
the test months have not been scored yet).
"""
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.ingest.utils import load_config
from src.models import data, metrics, production, report_errors, report_test, test_scoring
from src.models.fusion import SEEDS
from src.models.report_phase4 import config_run
from src.transform.schemas import PREV_STATUSES

ROOT = Path(__file__).resolve().parents[1]


def make_cfg(tmp_path: Path) -> dict:
    return {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "results"),
            "phase3_dir": str(tmp_path / "phase3"), "mlflow_tracking_uri": "file:///Z:/none",
            "cost_missed_delay": 1.0, "cost_false_alarm": 0.2,
            "split": {"train": ["2024-01-01", "2025-12-31"],
                      "validation": ["2026-01-01", "2026-02-28"],
                      "test": ["2026-03-01", "2026-10-27"]}}


def flights(n: int = 90, seed: int = 0) -> pd.DataFrame:
    """A hand-made analysis frame: every group of every grouping is used, edge values included."""
    rng = np.random.default_rng(seed)
    i = np.arange(n)
    y = np.array([-5, 3, 20, 45, 90, 150, 240, 500, 900])[i % 9].astype("float64")
    hour = np.array([0, 11, 12, 16, 17, 23, 5, 8, 20])[i % 9]
    buffer = np.array([np.nan, 20, 44.9, 45, 89.9, 90, 240, 60, np.nan])[i % 9]
    known = np.array([np.nan, -3, 0, 0.5, 14.9, 15, 59.9, 60, 300])[i % 9]
    return pd.DataFrame({
        "id_flight_key": [f"2026-03-{1 + k % 30:02d}|AA|{k}" for k in i],
        "id_date": pd.to_datetime([f"2026-03-{1 + k % 30:02d}" for k in i]),
        "id_origin": np.where(i % 2, "ATL", "ORD"), "month": "2026-03",
        "aux_origin_storm_day": i % 4 == 0, "aux_event_day": [None] * n,
        "radar_gap": i % 15 == 0,
        "y_dep_delay": y, "y_dep_del15": (y >= 15).astype("float64"),
        "next_label_ok": i % 3 != 0, "y_next_dep_delay": y[::-1].copy(),
        "y_next_dep_del15": (y[::-1] >= 15).astype("float64"),
        **{f"pred_{m}": y * 0.3 + rng.normal(0, 5, n) for m, _ in report_errors.MODELS},
        **{f"late_{m}": np.clip((y >= 15) * 0.4 + rng.uniform(0, 0.6, n), 0, 1)
           for m, _ in report_errors.MODELS},
        **{f"next_{m}": y[::-1] * 0.2 + rng.normal(0, 5, n) for m, _ in report_errors.MODELS},
        "x_dep_hour_local": hour.astype("float64"), "x_buffer_min": buffer,
        "x_prev_status": pd.Categorical(np.array(PREV_STATUSES, dtype=object)[i % 7]),
        "x_chain_leg_number": (1 + i % 8).astype("float64"), "x_chain_max_known_delay": known,
        "x_o_radar_share_ge40": np.where(i % 5 == 0, 2.0, 0.0)})


# ---- every flight in exactly one group ----------------------------------------------------------

def test_every_grouping_puts_every_flight_in_exactly_one_group():
    f = flights()
    for name, group_of in {**report_errors.GROUPINGS, **report_errors.NEXT_GROUPINGS}.items():
        labels = group_of(f)
        assert len(labels) == len(f), name
        assert not pd.isna(labels).any(), name
        assert set(labels.categories) >= set(labels.astype(str)), name
        # the groups partition the flights: their sizes add up to the number of flights
        assert sum(int((labels == g).sum()) for g in labels.categories) == len(f), name


def test_group_edges():
    f = flights(9)
    time = report_errors.time_group(f).astype(str)
    assert list(time[:6]) == ["morning (before 12:00)", "morning (before 12:00)",
                              "midday (12:00-16:59)", "midday (12:00-16:59)",
                              "evening (17:00 or later)", "evening (17:00 or later)"]
    buffer = report_errors.buffer_group(f).astype(str)
    assert list(buffer[:7]) == ["no valid previous leg", "short (under 45 min)",
                                "short (under 45 min)", "normal (45-89 min)",
                                "normal (45-89 min)", "long (90 min or more)",
                                "long (90 min or more)"]
    known = report_errors.known_group(f).astype(str)
    assert list(known) == ["nothing known", "on time or early", "on time or early",
                           "under 15 min late", "under 15 min late", "15-59 min late",
                           "15-59 min late", "60 min or more late", "60 min or more late"]
    f["x_chain_leg_number"] = [1, 2, 3, 4, 5, 6, 7, 12, 1]
    assert list(report_errors.position_group(f).astype(str)[:8]) == [
        "1st leg of its chain", "2nd leg", "3rd leg", "4th or 5th leg", "4th or 5th leg",
        "6th leg or later", "6th leg or later", "6th leg or later"]
    bins = report_errors.delay_bins([14.99, 15, 59.9, 60, 179.9, 180, 359.9, 360, 5000])
    assert list(bins.astype(str)) == ["on time (under 15 min)", "15-59 min", "15-59 min",
                                      "1-3 h", "1-3 h", "3-6 h", "3-6 h", "6 h or more",
                                      "6 h or more"]


def test_a_flight_outside_every_group_fails():
    for column, value in (("x_dep_hour_local", np.nan), ("x_dep_hour_local", 24.0),
                          ("x_chain_leg_number", np.nan)):
        f = flights(9)
        f.loc[0, column] = value
        group_of = (report_errors.time_group if column == "x_dep_hour_local"
                    else report_errors.position_group)
        with pytest.raises(ValueError):
            group_of(f)
    f = flights(9)
    f["x_prev_status"] = f["x_prev_status"].astype(object)
    f.loc[0, "x_prev_status"] = "unknown status"
    with pytest.raises(ValueError, match="fall in no group"):
        report_errors.status_group(f)
    with pytest.raises(ValueError):
        report_errors.delay_bins([1.0, np.nan])


# ---- differences: the intervals of notebook 06 --------------------------------------------------

def test_the_difference_interval_is_the_one_of_notebook_06():
    f = flights(300, seed=3)
    base = pd.DataFrame({"id_flight_key": f["id_flight_key"], "id_date": f["id_date"],
                         "y_dep_delay": f["y_dep_delay"], "y_dep_del15": f["y_dep_del15"],
                         "next_label_ok": f["next_label_ok"],
                         "y_next_dep_delay": f["y_next_dep_delay"],
                         "pred_delay": f["pred_xgboost"], "pred_late15": f["late_xgboost"],
                         "pred_next_delay": f["next_xgboost"]})
    other = base.assign(pred_delay=f["pred_average"], pred_late15=f["late_average"],
                        pred_next_delay=f["next_average"])
    expected = report_test.compare_parts(report_test.block_parts(base, base),
                                         report_test.block_parts(base, other))
    err = report_errors._errors(f)
    got = report_errors.difference(err["average"] - err["xgboost"], f["id_date"])
    assert got["diff"] == pytest.approx(expected["mae_diff"])
    assert (got["low"], got["high"]) == pytest.approx(expected["mae_interval"])
    assert got["days"] == 30


def test_too_few_days_give_no_interval():
    d = report_errors.difference([1.0, 2.0, 3.0], pd.to_datetime(["2026-04-01"] * 2
                                                                 + ["2026-04-02"]))
    assert d["diff"] == pytest.approx(2.0) and np.isnan(d["low"]) and d["days"] == 2
    assert report_errors.difference_text(d) == "+2.00 (2 days: no interval)"


# ---- the worst flights --------------------------------------------------------------------------

def test_the_worst_flights_selection_is_reproducible():
    f = flights(60, seed=1)
    f["pred_average"] = 0.0
    f.loc[[5, 17, 40], "y_dep_delay"] = 2000.0               # a three-way tie at the top
    worst = report_errors.worst_flights(f, n=8)
    keys = list(worst["id_flight_key"])
    assert keys[:3] == sorted(f.loc[[5, 17, 40], "id_flight_key"])     # ties: by flight key
    assert worst["abs_error"].is_monotonic_decreasing
    for seed in range(5):                                     # any row order: same selection
        shuffled = f.sample(frac=1, random_state=seed).reset_index(drop=True)
        assert list(report_errors.worst_flights(shuffled, n=8)["id_flight_key"]) == keys
    err = np.abs(f["y_dep_delay"] - f["pred_average"])
    assert sorted(err.nlargest(8).round(9)) == sorted(worst["abs_error"].round(9))
    # the 900-minute ties after the three 2000s are ordered by flight key as well
    assert keys[3:] == sorted(keys[3:])
    assert len(report_errors.worst_flights(f, n=500)) == len(f)


def _row(**values) -> pd.Series:
    base = {"aux_event_day": None, "x_chain_max_known_delay": np.nan,
            "aux_prev_break_reason_sched": None, "aux_buffer_min_sched": np.nan,
            "x_prev_status": "in the air", "x_prev_dep_delay": 3.0, "x_prev_arr_delay": np.nan,
            "x_prev_known_min_delay": np.nan,
            **{c: 0.0 for c in report_errors.CAUSES}}
    return pd.Series({**base, **values})


def test_the_reasons_follow_their_written_order():
    r = report_errors.reason
    assert r(_row(aux_event_day="it_outage", x_chain_max_known_delay=300)) == "event day"
    assert r(_row(x_chain_max_known_delay=60, aux_CarrierDelay=900)) == \
        "delay already known at T_pred"
    assert r(_row(x_chain_max_known_delay=59, aux_CarrierDelay=900)) == \
        "airline problem (BTS cause)"
    for swap in report_errors.SWAP_REASONS:
        assert r(_row(aux_prev_break_reason_sched=swap, aux_CarrierDelay=900)) == \
            "aircraft swap pattern"
    assert r(_row(aux_prev_break_reason_sched="ground_too_long", aux_LateAircraftDelay=500)) \
        == "late aircraft (BTS cause)"
    assert r(_row(aux_WeatherDelay=200, aux_CarrierDelay=100)) == \
        "weather or air traffic (BTS cause)"
    assert r(_row(aux_NASDelay=200)) == "weather or air traffic (BTS cause)"
    assert r(_row()) == "other or no cause recorded"
    assert r(_row(aux_SecurityDelay=30)) == "other or no cause recorded"
    assert report_errors.bts_causes(_row(aux_CarrierDelay=10, aux_NASDelay=np.nan,
                                         aux_LateAircraftDelay=50)) == \
        [("late aircraft", 50.0), ("airline", 10.0)]


def test_what_was_known_at_t_pred():
    k = report_errors.known_text
    assert k(_row(x_prev_dep_delay=37.0)) == "previous leg in the air, +37 min"
    assert k(_row(x_prev_status="arrived", x_prev_arr_delay=-4.0)) == \
        "previous leg arrived, -4 min"
    assert k(_row(x_prev_status="late, still on the ground", x_prev_known_min_delay=25.0)) == \
        "previous leg still on the ground, 25+ min late"
    assert k(_row(x_prev_status="broken link", aux_prev_break_reason_sched="ground_too_long",
                  aux_buffer_min_sched=510.0)) == "long stop before (8.5 h), nothing known"
    assert k(_row(x_prev_status="broken link", aux_prev_break_reason_sched="ground_too_short",
                  aux_buffer_min_sched=-205.0)) == "swap pattern: legs overlap"
    assert k(_row(x_prev_status="broken link", aux_prev_break_reason_sched="ground_too_short",
                  aux_buffer_min_sched=12.0)) == "swap pattern: turnaround under 20 min"
    assert k(_row(x_prev_status="broken link", aux_prev_break_reason_sched="airport_mismatch")) \
        == "swap pattern: previous leg ended at another airport"
    assert k(_row(x_prev_status="not due yet")) == "previous leg not due yet"
    assert k(_row(x_prev_status="no previous leg")) == "no previous leg"


# ---- alerts of the production model --------------------------------------------------------------

def test_the_alert_columns_follow_the_threshold():
    threshold = 0.3
    f = flights(9)
    f["y_dep_delay"] = [0.0, 0.0, 0.0, 0.0, 20.0, 20.0, 90.0, 200.0, 400.0]
    # equal to the threshold = an alert; just below = none
    f["late_average"] = [0.3, 0.1, 0.2, np.nextafter(0.3, 0), 0.9, 0.3, 0.31, 0.95, 0.29]
    f["late_xgboost"] = f["late_fusion"] = 1.0        # only the production model raises alerts
    f["aux_prev_break_reason_sched"] = None
    for column, value in (("id_airline", "AA"), ("id_flight_number", 1.0), ("id_dest", "DFW"),
                          ("aux_buffer_min_sched", np.nan), ("x_prev_dep_delay", 0.0),
                          ("x_prev_arr_delay", 0.0), ("x_prev_known_min_delay", 0.0),
                          *((c, 0.0) for c in report_errors.CAUSES)):
        f[column] = value

    sizes = report_errors.delay_size_table(f, threshold)["alert raised (%)"]
    assert sizes.to_dict() == {"on time (under 15 min)": 25.0, "15-59 min": 100.0,
                               "1-3 h": 100.0, "3-6 h": 100.0, "6 h or more": 0.0}

    column = report_errors.worst_table(f, threshold)["chance of 15+ min / alert"]
    assert list(column) == ["0.30 / yes", "0.10 / no", "0.20 / no", "0.30 / no", "0.90 / yes",
                            "0.30 / yes", "0.31 / yes", "0.95 / yes", "0.29 / no"]


# ---- hindsight of the tail number ---------------------------------------------------------------

def test_the_swap_table_by_hand():
    # real delay, link to the previous leg, then the average / XGBoost: chance and minutes
    f = pd.DataFrame([
        (0.0, "in the air", None, 0.1, 0.2, 0.0, 2.0),                       # errors 0 / 2
        (200.0, "in the air", None, 0.5, 0.1, 100.0, 90.0),                  # 100 / 110
        (10.0, "in the air", None, 0.1, 0.1, 6.0, 10.0),                     # 4 / 0
        (0.0, "broken link", "ground_too_long", 0.2, 0.3, 4.0, 4.0),         # 4 / 4
        (240.0, "broken link", "ground_too_long", 0.1, 0.2, 40.0, 30.0),     # 200 / 210
        (300.0, "broken link", "ground_too_short", 0.9, 0.8, 100.0, 80.0),   # 200 / 220
        (20.0, "broken link", "airport_mismatch", 0.3, 0.7, 10.0, 14.0),     # 10 / 6
        (5.0, "broken link", "airport_mismatch", 0.6, 0.4, 15.0, 5.0),       # 10 / 0
    ], columns=["y_dep_delay", "x_prev_status", "aux_prev_break_reason_sched", "late_average",
                "late_xgboost", "pred_average", "pred_xgboost"])
    f["y_dep_del15"] = (f["y_dep_delay"] >= 15).astype("float64")
    f["id_date"] = pd.to_datetime(["2026-03-01", "2026-03-02"] * 4)
    f["pred_fusion"] = f["late_fusion"] = 0.0
    table = report_errors.swap_table(f, threshold=0.3)
    days = "(2 days: no interval)"
    assert table.apply(list, axis=1).to_dict() == {
        "every test flight": ["8", "50.0", "35.0", "66.000 / 69.000", f"-3.000 {days}",
                              "0.6875 / 0.6250", "66.7"],         # 11 and 10 of 16 pairs
        "without the swap pattern": ["5", "40.0", "20.0", "61.600 / 65.200", f"-3.600 {days}",
                                     "0.6667 / 0.3333", "50.0"],  # 4 and 2 of 6 pairs
        "swap pattern only": ["3", "66.7", "60.0", "73.333 / 75.333", f"-2.000 {days}",
                              "0.5000 / 1.0000", "100.0"],
        "other broken links": ["2", "50.0", "15.0", "102.000 / 107.000", f"-5.000 {days}",
                               "0.0000 / 0.0000", "0.0"]}


# ---- the module reads the test months only after the marker, and never writes ------------------

WRITE_CALLS = (r"\.to_parquet\(", r"\.to_csv\(", r"\.to_pickle\(", r"\.to_json\(",
               r"write_text\(", r"write_bytes\(", r"\bopen\(", r"mkdir\(", r"savefig\(",
               r"json\.dump\(", r"\bshutil\b", r"\.rename\(", r"\.replace\(\s*Path",
               r"unlink\(", r"rmtree\(", r"\.touch\(", r"mlflow", r"np\.save", r"\.to_excel\(")


def test_report_errors_holds_no_write_call():
    source = (ROOT / "src" / "models" / "report_errors.py").read_text(encoding="utf-8")
    found = [p for p in WRITE_CALLS if re.search(p, source)]
    assert found == []
    assert len(re.findall(r"allow_test\s*=\s*True", source)) == 1      # Gold test rows only


def _write_fake_results(cfg: dict, f: pd.DataFrame) -> None:
    """A results folder and a Gold test month as part 3 leaves them, for the runs this module
    reads (hand-made values)."""
    res = Path(cfg["results_dir"])
    keys = f[["id_flight_key", "id_date", "id_origin", "aux_origin_storm_day", "aux_event_day",
              "y_dep_delay", "y_dep_del15"]].copy()
    nxt = f[["next_label_ok", "y_next_dep_delay", "y_next_dep_del15"]]
    runs = [production.XGB_RUN, production.AVERAGE_RUN, production.FUSION_RUN]
    runs += [config_run(spec, seed) for _, spec in report_errors.RADAR for seed in SEEDS]
    runs = list(dict.fromkeys(runs))
    for run in runs:
        (res / run / "test").mkdir(parents=True, exist_ok=True)
        (res / run / "test" / "metrics.json").write_text("{}", encoding="utf-8")
        if run == production.XGB_RUN:
            preds = keys.assign(pred_xgb_delay=f["pred_xgboost"], pred_xgb_late15=f["late_xgboost"])
            labelled = f[f["next_label_ok"]]
            preds.to_parquet(res / run / "test" / "predictions.parquet")
            labelled[["id_flight_key", "y_next_dep_delay", "y_next_dep_del15"]].assign(
                pred_next_xgb=labelled["next_xgboost"]).to_parquet(
                res / run / "test" / "next_predictions.parquet")
            continue
        name = "average" if run == production.AVERAGE_RUN else "fusion"
        preds = pd.concat([keys, nxt], axis=1).assign(
            pred_delay=f[f"pred_{name}"], pred_late15=f[f"late_{name}"],
            pred_next_delay=f[f"next_{name}"])
        preds.to_parquet(res / run / "test" / "predictions.parquet")
        preds.to_parquet(res / run / "predictions.parquet")            # validation stand-in
    freeze = {"models": [{"run": run, "model": "x"} for run in runs]}
    (res / production.FREEZE_FILE).write_text(json.dumps(freeze), encoding="utf-8")
    (res / test_scoring.MARKER_FILE).write_text('{"opened": "2026-12-01 13:12:03"}',
                                                encoding="utf-8")
    f[["id_flight_key", "month", "radar_gap"]].assign(
        o_radar_gap=f["radar_gap"], d_radar_gap=False).to_parquet(
        res / "phase4_test_flights.parquet")
    gold = f[["id_flight_key", "x_dep_hour_local", "x_buffer_min", "x_chain_leg_number",
              "x_chain_max_known_delay", "x_o_radar_share_ge40", "y_dep_delay"]].copy()
    n = len(f)
    gold["x_prev_status"] = f["x_prev_status"].astype(str)
    for col in report_errors.GOLD_DETAILS:
        if col not in gold:
            gold[col] = (["AA"] * n if col in ("id_airline", "id_dest", "id_tail")
                         else [None] * n if col == "aux_prev_break_reason_sched"
                         else np.arange(n, dtype="float64"))
    gold["label_ok"] = True
    folder = Path(cfg["data_dir"]) / "gold"
    folder.mkdir(parents=True)
    gold.to_parquet(folder / "gold_2026_03.parquet")


def _snapshot(root: Path) -> dict:
    return {str(p): (p.stat().st_size, p.stat().st_mtime_ns,
                     hashlib.sha256(p.read_bytes()).hexdigest())
            for p in sorted(root.rglob("*")) if p.is_file()}


def test_report_errors_never_writes(tmp_path):
    cfg = make_cfg(tmp_path)
    f = flights(90, seed=2)
    _write_fake_results(cfg, f)
    Path(cfg["phase3_dir"]).mkdir()
    before = _snapshot(tmp_path)
    got = report_errors.analysis_frame(cfg)
    assert len(got) == len(f) and set(got["id_flight_key"]) == set(f["id_flight_key"])
    report_errors.overall_table(got)
    report_errors.overall_differences(got, n_boot=50)
    for grouping in report_errors.GROUPINGS:
        report_errors.group_table(got, grouping, n_boot=50)
    for grouping in report_errors.NEXT_GROUPINGS:
        report_errors.next_group_table(got, grouping, n_boot=50)
    report_errors.next_delay_table(got, n_boot=50)
    preds = report_errors.radar_predictions(cfg, got)
    report_errors.radar_table(got, preds, n_boot=50)
    report_errors.radar_push_table(cfg, got, preds)
    report_errors.storm_delay_facts(cfg, got)
    worst = report_errors.worst_flights(got)
    report_errors.worst_table(worst, 0.3)
    report_errors.reason_counts(worst)
    report_errors.airline_table(got, worst)
    report_errors.delay_size_table(got, 0.3)
    report_errors.known_delay_outcomes(got)
    report_errors.delay_size_chart(got)
    report_errors.swap_table(got, 0.3, n_boot=50)
    assert _snapshot(tmp_path) == before          # nothing written, nothing changed or added


def test_the_gold_test_rows_need_the_marker(tmp_path):
    cfg = make_cfg(tmp_path)
    f = flights(30)
    _write_fake_results(cfg, f)
    marker = Path(cfg["results_dir"]) / test_scoring.MARKER_FILE
    marker.unlink()
    with pytest.raises(data.TestSetLocked):
        report_errors.read_gold_test(cfg, ["id_flight_key"])
    marker.write_text("{}", encoding="utf-8")
    (Path(cfg["results_dir"]) / production.FUSION_RUN / "test" / "metrics.json").unlink()
    with pytest.raises(RuntimeError, match="no test results"):
        report_errors.analysis_frame(cfg)


# ---- the real test months (skip until they are scored) ------------------------------------------

@pytest.fixture(scope="module")
def real_frame():
    cfg = load_config()
    if not (production.results_dir(cfg) / test_scoring.MARKER_FILE).exists():
        pytest.skip("the test months have not been scored yet")
    return cfg, report_errors.analysis_frame(cfg)


@pytest.mark.data
def test_the_real_groups_cover_every_test_flight_once(real_frame):
    cfg, f = real_frame
    window = json.loads((production.results_dir(cfg) / test_scoring.WINDOW_FILE)
                        .read_text(encoding="utf-8"))
    assert len(f) == window["rows"] and f["id_flight_key"].is_unique
    for name, group_of in report_errors.GROUPINGS.items():
        labels = group_of(f)
        assert not pd.isna(labels).any() and len(labels) == len(f), name
    n = f[f["next_label_ok"]]
    for name, group_of in report_errors.NEXT_GROUPINGS.items():
        assert not pd.isna(group_of(n)).any(), name


@pytest.mark.data
def test_the_real_scores_match_the_saved_test_metrics(real_frame):
    cfg, f = real_frame
    for name, model in report_errors.MODELS:
        run = production.XGB_RUN if model == "xgboost" else model
        saved = json.loads((test_scoring.test_dir(cfg, run) / "metrics.json")
                           .read_text(encoding="utf-8"))
        scores = saved["models"]["xgboost"] if model == "xgboost" else saved["model"]
        assert metrics.mae(f["y_dep_delay"], f[f"pred_{name}"]) == pytest.approx(scores["mae"])


@pytest.mark.data
def test_the_real_worst_flights_are_reproducible(real_frame):
    _, f = real_frame
    worst = report_errors.worst_flights(f)
    shuffled = f.sample(frac=1, random_state=7).reset_index(drop=True)
    assert list(report_errors.worst_flights(shuffled)["id_flight_key"]) == \
        list(worst["id_flight_key"])
