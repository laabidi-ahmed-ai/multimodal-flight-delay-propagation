"""Tests of Phase 4 part 3: the test-month inputs (src/models/test_inputs.py) and the scoring of
every frozen model (src/models/test_scoring.py): new files only, the validation re-score check,
the one-time marker, the frozen thresholds.

Hand-made inputs only, except the tests marked data (they read the real results and skip when
the test months have not been scored yet).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from src.ingest.utils import load_config
from src.models import embed, metrics, production, rotation, test_inputs, test_scoring, units
from src.models.test_scoring import Scored

COSTS = {"cost_missed_delay": 1.0, "cost_false_alarm": 0.2}


def make_cfg(tmp_path: Path) -> dict:
    return {"data_dir": str(tmp_path / "data"), "results_dir": str(tmp_path / "results"),
            "phase3_dir": str(tmp_path / "phase3"), "mlflow_tracking_uri": "file:///Z:/none",
            **COSTS,
            "split": {"train": ["2024-01-01", "2025-12-31"],
                      "validation": ["2026-01-01", "2026-02-28"],
                      "test": ["2026-03-01", "2026-10-27"]}}


def fake_manifest(paths) -> dict:
    return {"models": [{"run": "r", "model": "fusion", "family": "phase4_fusion",
                        "files": {Path(p).name: {"path": str(p), "sha256": "x"}
                                  for p in paths}}],
            "encoders": {}}


def frame(n: int = 400, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    y = rng.gamma(1.0, 15.0, n) - 5
    return pd.DataFrame({
        "id_flight_key": [f"2026-03-{1 + i % 28:02d}|AA|{i}" for i in range(n)],
        "id_date": pd.to_datetime([f"2026-03-{1 + i % 28:02d}" for i in range(n)]),
        "id_origin": pd.Categorical(np.where(np.arange(n) % 2, "ATL", "ORD")),
        "aux_origin_storm_day": np.arange(n) % 7 == 0, "aux_event_day": [None] * n,
        "y_dep_delay": y.astype("float32"), "y_dep_del15": (y >= 15).astype("float32"),
        "pred_delay": (y + rng.normal(0, 5, n)).astype("float32"),
        "pred_late15": np.clip((y >= 15) * 0.5 + rng.uniform(0, 0.5, n), 0, 1)
        .astype("float32")})


# ---- the test-month inputs only ever go to new files --------------------------------------------

def test_test_inputs_go_to_new_files(tmp_path):
    cfg = make_cfg(tmp_path)
    tcfg = test_inputs.test_cfg(cfg)
    root = test_inputs.test_root(cfg).resolve()
    written = [units.units_dir(tcfg), embed.text_cache_file(tcfg, "metar", "decoded"),
               embed.radar_cache_dir(tcfg, "resnet18"), rotation.legs_file(tcfg),
               embed.cache_dir(tcfg)]
    frozen = [d.resolve() for d in test_inputs.frozen_dirs(cfg)]
    for path in written:
        path = path.resolve()
        assert root in path.parents or path == root
        assert not any(f == path or f in path.parents for f in frozen)
    listed = units.units_dir(cfg) / "flight_units.parquet"
    weights = tmp_path / "hub" / "resnet18.pth"
    manifest = fake_manifest([listed, weights])
    assert test_inputs.check_new_path(root, cfg, manifest) == root
    for bad in (units.units_dir(cfg), listed, embed.cache_dir(cfg) / "text" / "new.parquet",
                units.phase3_dir(cfg),               # a parent of the frozen folders
                weights, weights.parent):            # a frozen file, a parent of one
        with pytest.raises(ValueError):
            test_inputs.check_new_path(bad, cfg, manifest)


def test_a_changed_frozen_file_is_detected(tmp_path):
    cfg = make_cfg(tmp_path)
    for folder in test_inputs.frozen_dirs(cfg):
        folder.mkdir(parents=True)
        (folder / "a.parquet").write_bytes(b"1234")
    before = test_inputs.snapshot(cfg)
    assert len(before) == 2
    root = test_inputs.test_root(cfg)
    (root / "units").mkdir(parents=True)
    (root / "units" / "flight_units.parquet").write_bytes(b"new")      # a new file: fine
    assert test_inputs.changed_files(before, test_inputs.snapshot(cfg)) == []
    (units.units_dir(cfg) / "a.parquet").write_bytes(b"123456")        # a frozen file changes
    assert test_inputs.changed_files(before, test_inputs.snapshot(cfg)) == \
        [str(units.units_dir(cfg) / "a.parquet")]


def test_the_inputs_needed_follow_the_freeze():
    manifest = {"models": [
        {"family": "phase3", "settings": {"kind": "text", "representation": "raw"}},
        {"family": "phase3", "settings": {"kind": "radar", "encoder": "small_cnn"}},
        {"family": "phase3", "settings": {"kind": "tabular"}},
        {"family": "phase4_fusion", "settings": {"modalities": ["text", "radar"]}}]}
    forms, encoders = test_inputs.inputs_needed(manifest)
    assert forms == [("metar", "decoded"), ("metar", "raw"), ("taf", "decoded"), ("taf", "raw")]
    assert encoders == ["resnet18", "small_cnn"]


def test_test_months_are_the_test_split_months_with_gold(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    monkeypatch.setattr(test_inputs.data, "gold_months_on_disk",
                        lambda c: ["2026-01", "2026-02", "2026-03", "2026-04"])
    assert test_inputs.test_months(cfg) == ["2026-03", "2026-04"]
    monkeypatch.setattr(test_inputs.data, "gold_months_on_disk", lambda c: ["2026-01"])
    with pytest.raises(FileNotFoundError):
        test_inputs.test_months(cfg)


def test_a_restricted_table_gives_every_flight_the_same_vector():
    keys = pa.array(["a", "b", "c", "d", "e"], type=pa.large_string())
    rows_of_unit = np.array([0, 1, 1, 2, 3])            # b and c share a cached text
    matrix = np.arange(8, dtype=np.float16).reshape(4, 2)
    needed = pa.array(["c", "e", "b"])
    new_keys, new_rows, new_matrix = test_scoring.subset_table(keys, rows_of_unit, matrix,
                                                               needed)
    assert new_keys.to_pylist() == ["c", "e", "b"]
    old = {k: matrix[r] for k, r in zip(keys.to_pylist(), rows_of_unit, strict=True)}
    for k, r in zip(new_keys.to_pylist(), new_rows, strict=True):
        assert (new_matrix[r] == old[k]).all()
    assert len(new_matrix) == 2                          # only the rows that are used
    with pytest.raises(ValueError, match="no cached embedding"):
        test_scoring.subset_table(keys, rows_of_unit, matrix, pa.array(["a", "zz"]))


# ---- the validation re-score check --------------------------------------------------------------

def test_xgboost_and_rules_must_come_back_identical():
    saved = frame()
    fresh = saved.sample(frac=1, random_state=1).copy()            # another order is fine
    diffs = test_scoring.max_differences(saved, fresh, ["pred_delay", "pred_late15"])
    assert diffs == {"pred_delay": 0.0, "pred_late15": 0.0}
    assert test_scoring.judge("xgboost", diffs)["passed"]
    fresh.loc[fresh.index[3], "pred_delay"] += 1e-6
    tiny = test_scoring.max_differences(saved, fresh, ["pred_delay", "pred_late15"])
    assert not test_scoring.judge("xgboost", tiny)["passed"]
    assert not test_scoring.judge("naive_upstream", tiny)["passed"]
    assert test_scoring.judge("fusion", tiny)["passed"]             # a network: GPU rounding


def test_a_network_may_differ_by_gpu_rounding_only():
    ok = test_scoring.judge("fusion", {"pred_delay": 9e-4, "pred_late15": 9e-5,
                                       "pred_next_delay": 5e-4})
    assert ok["passed"] and ok["rule"] == "GPU rounding only"
    for diffs in ({"pred_delay": 2e-3, "pred_late15": 0.0},
                  {"pred_delay": 0.0, "pred_late15": 2e-4},
                  {"pred_delay": 0.0, "pred_late15": 0.0, "pred_next_delay": 0.01}):
        assert not test_scoring.judge("unimodal", diffs)["passed"]


def test_a_missing_value_or_other_flights_fail_the_rescore():
    saved = frame()
    fresh = saved.copy()
    fresh.loc[5, "pred_delay"] = np.nan
    diffs = test_scoring.max_differences(saved, fresh, ["pred_delay"])
    assert diffs["pred_delay"] == float("inf")
    assert not test_scoring.judge("fusion", diffs)["passed"]
    with pytest.raises(ValueError, match="not the saved flights"):
        test_scoring.max_differences(saved, fresh.iloc[1:], ["pred_delay"])


def _fake_run(cfg: dict, run: str, preds: pd.DataFrame, scores: dict) -> None:
    folder = production.run_dir(cfg, run)
    folder.mkdir(parents=True)
    preds.to_parquet(folder / "predictions.parquet", index=False)
    (folder / "metrics.json").write_text(json.dumps({"model": scores}), encoding="utf-8")


def test_the_frozen_thresholds_must_reproduce_the_saved_validation_scores(tmp_path):
    """On validation the test metrics (frozen thresholds) must give back the saved scores:
    exactly for XGBoost + embeddings, reported only for a network."""
    cfg = make_cfg(tmp_path)
    preds = frame()
    y15, score = preds["y_dep_del15"], preds["pred_late15"]
    saved = metrics.at_threshold(y15, score, metrics.best_f1_threshold(y15, score))
    saved["cost_threshold"] = metrics.best_cost_threshold(y15, score, 1.0, 0.2)
    saved["cost_per_1000"] = metrics.alert_cost(y15, score >= saved["cost_threshold"], 1.0, 0.2)
    saved["mae"] = metrics.mae(preds["y_dep_delay"], preds["pred_delay"])
    entry = {"model": "xgboost_embeddings", "family": "phase4_production",
             "thresholds": {"best_f1": saved["threshold"],
                            "cheapest_cost": saved["cost_threshold"]}}
    unit = {"run": "p4_xgb_embeddings", "entries": [entry]}
    scored = Scored(unit["run"], {"xgboost_embeddings": production.standard_frame(preds)},
                    {"predictions.parquet": preds})
    _fake_run(cfg, unit["run"], preds, saved)
    (record,) = test_scoring.compare_with_saved(cfg, unit, scored, COSTS)
    assert record["passed"] and record["metrics_max_diff"] == 0.0
    bad = {**saved, "precision": saved["precision"] + 0.01}
    (production.run_dir(cfg, unit["run"]) / "metrics.json").write_text(
        json.dumps({"model": bad}), encoding="utf-8")
    (record,) = test_scoring.compare_with_saved(cfg, unit, scored, COSTS)
    assert not record["passed"] and record["metrics_columns"]["precision"] > 0.009
    entry["model"], unit["entries"] = "fusion", [entry]          # a network: reported only
    scored.frames = {"fusion": scored.frames["xgboost_embeddings"]}
    (record,) = test_scoring.compare_with_saved(cfg, unit, scored, COSTS)
    assert record["passed"] and record["metrics_max_diff"] > 0.009


# ---- the frozen thresholds are used unchanged ---------------------------------------------------

def test_the_frozen_thresholds_are_used_unchanged(monkeypatch):
    def refuse(*args, **kwargs):
        raise AssertionError("a threshold must never be chosen on the test rows")

    monkeypatch.setattr(metrics, "best_f1_threshold", refuse)
    monkeypatch.setattr(metrics, "best_cost_threshold", refuse)
    f = frame()
    entry = {"thresholds": {"best_f1": 0.37, "cheapest_cost": 0.21}}
    t = test_scoring.thresholds_used(entry)
    assert t == {"best_f1": 0.37, "cheapest_cost": 0.21}
    out = test_scoring.frozen_scores(f, t, COSTS, True, {})
    assert out["threshold"] == 0.37 and out["cost_threshold"] == 0.21
    alert, late = f["pred_late15"] >= 0.37, f["y_dep_del15"] == 1
    assert out["precision"] == pytest.approx((alert & late).sum() / alert.sum())
    assert out["recall"] == pytest.approx((alert & late).sum() / late.sum())
    cheap = f["pred_late15"] >= 0.21
    assert out["cost_per_1000"] == pytest.approx(
        1000 * ((late & ~cheap).sum() * 1.0 + (~late & cheap).sum() * 0.2) / len(f))
    # a cheapest-cost threshold frozen as null (+inf) means "no alert at all"
    none = test_scoring.frozen_scores(
        f, test_scoring.thresholds_used({"thresholds": {"best_f1": 0.37,
                                                        "cheapest_cost": None}}),
        COSTS, True, {})
    assert none["cost_alert_share"] == 0.0
    assert none["cost_per_1000"] == pytest.approx(1000 * late.mean())


# ---- the one-time marker and finished models ----------------------------------------------------

def test_the_marker_is_written_once_and_guards_the_freeze(tmp_path):
    cfg = make_cfg(tmp_path)
    Path(cfg["results_dir"]).mkdir(parents=True)
    first = test_scoring.open_test(cfg, {"opened": "2026-12-01 14:00:00",
                                         "freeze_sha256": "abc"})
    again = test_scoring.open_test(cfg, {"opened": "2026-12-02 09:00:00",
                                         "freeze_sha256": "abc"})
    assert again["opened"] == first["opened"] == "2026-12-01 14:00:00"   # never rewritten
    with pytest.raises(RuntimeError, match="freeze changed"):
        test_scoring.open_test(cfg, {"opened": "x", "freeze_sha256": "other"})


def _unit_and_score(run: str = "p4_cross_attention_s2026_v2"):
    preds = frame()
    entry = {"run": run, "model": "fusion", "family": "phase4_fusion", "production": False,
             "files": {"model.pt": {"sha256": "s"}},
             "thresholds": {"best_f1": 0.3, "cheapest_cost": 0.2},
             "settings": {"modalities": ["tabular"]}}
    unit = {"run": run, "entries": [entry]}
    scored = Scored(run, {"fusion": production.standard_frame(preds)},
                    {"predictions.parquet": preds})
    reports = {"fusion": test_scoring.model_report(scored.frames["fusion"], entry, COSTS, {})}
    return unit, scored, reports


def test_finished_test_results_are_never_overwritten(tmp_path):
    cfg = make_cfg(tmp_path)
    unit, scored, reports = _unit_and_score()
    folder = production.run_dir(cfg, unit["run"])
    (folder / "test.part").mkdir(parents=True)                    # a crash left this behind
    (folder / "test.part" / "junk.txt").write_text("half written")
    marker = {"freeze_sha256": "abc"}
    out = test_scoring.write_test_results(cfg, unit, scored, reports, marker,
                                          ("2026-03", "2026-08"),
                                          log_fn=lambda *a: {"fusion": "id"})
    assert out == folder / "test" and test_scoring.is_finished(cfg, unit["run"])
    assert not (folder / "test.part").exists() and not (out / "junk.txt").exists()
    saved = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    assert saved["thresholds"] == {"best_f1": 0.3, "cheapest_cost": 0.2}
    assert saved["model"]["threshold"] == 0.3 and saved["mlflow_run_ids"] == {"fusion": "id"}
    before = (out / "metrics.json").read_bytes()
    with pytest.raises(FileExistsError, match="never overwritten"):
        test_scoring.write_test_results(cfg, unit, scored, reports, marker,
                                        ("2026-03", "2026-08"), log_fn=lambda *a: {})
    assert (out / "metrics.json").read_bytes() == before


def test_only_the_missing_models_are_scored_and_the_average_comes_last(tmp_path):
    cfg = make_cfg(tmp_path)
    models = [{"run": "p4_average_x", "model": "average", "family": "phase4_production"},
              {"run": "p4_cross_attention_s2026_v2", "model": "fusion",
               "family": "phase4_fusion"},
              {"run": "p3_text_raw", "model": "unimodal", "family": "phase3"},
              {"run": "main_2024_2025", "model": "constant", "family": "phase2"},
              {"run": "main_2024_2025", "model": "xgboost", "family": "phase2"},
              {"run": "p4_xgb_embeddings", "model": "xgboost_embeddings",
               "family": "phase4_production"}]
    work = test_scoring.work_units({"models": models})
    assert [u["run"] for u in work] == ["main_2024_2025", "p4_xgb_embeddings", "p3_text_raw",
                                        "p4_cross_attention_s2026_v2", "p4_average_x"]
    assert len(work[0]["entries"]) == 2                           # one unit per run folder
    done = production.run_dir(cfg, "p3_text_raw") / "test"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    todo = [u["run"] for u in work if not test_scoring.is_finished(cfg, u["run"])]
    assert "p3_text_raw" not in todo and len(todo) == 4


def test_the_test_months_stay_closed_without_a_passed_rescore(tmp_path, monkeypatch):
    cfg = make_cfg(tmp_path)
    results = Path(cfg["results_dir"])
    results.mkdir(parents=True)
    (results / production.FREEZE_FILE).write_text("{}")
    manifest = {"models": []}
    with pytest.raises(FileNotFoundError, match="rescore first"):
        test_scoring.check_ready(cfg, manifest)
    sha = test_inputs.freeze_sha(cfg)
    code = test_scoring.scoring_code_sha()
    rescore = {"passed": False, "freeze_sha256": sha, "scoring_code_sha256": code}
    path = results / test_scoring.RESCORE_FILE
    path.write_text(json.dumps(rescore))
    with pytest.raises(RuntimeError, match="did not pass"):
        test_scoring.check_ready(cfg, manifest)
    path.write_text(json.dumps({**rescore, "passed": True, "freeze_sha256": "other"}))
    with pytest.raises(RuntimeError, match="another freeze"):
        test_scoring.check_ready(cfg, manifest)
    changed = {**code, "src/models/fusion.py": "0" * 64}
    path.write_text(json.dumps({**rescore, "passed": True, "scoring_code_sha256": changed}))
    with pytest.raises(RuntimeError, match="scoring code changed"):
        test_scoring.check_ready(cfg, manifest)
    path.write_text(json.dumps({**rescore, "passed": True}))
    with pytest.raises(FileNotFoundError, match="test_inputs"):           # no inputs yet
        test_scoring.check_ready(cfg, manifest)


def test_the_next_leg_is_scored_only_where_a_model_predicts_it():
    f = production.standard_frame(frame())
    assert test_scoring.next_scores(f) is None                    # no next-leg column at all
    f["next_label_ok"] = np.arange(len(f)) % 2 == 0
    f["y_next_dep_delay"], f["y_next_dep_del15"] = f["y_dep_delay"], f["y_dep_del15"]
    assert test_scoring.next_scores(f) is None                    # predictions all NaN
    f["pred_next_delay"] = f["pred_delay"]
    out = test_scoring.next_scores(f)
    assert out["rows"] == len(f) // 2
    part = f[f["next_label_ok"]]
    assert out["mae"] == pytest.approx(np.mean(np.abs(part["y_next_dep_delay"]
                                                      - part["pred_next_delay"])))


# ---- the report's day-block comparisons ---------------------------------------------------------

def test_the_faster_day_block_auc_is_the_same_matrix():
    from src.models import report_test

    rng = np.random.default_rng(3)
    n, n_days = 3000, 17
    y = (rng.uniform(size=n) < 0.3).astype(float)
    score = np.round(rng.uniform(size=n) + 0.3 * y, 2)          # rounded: many ties
    codes = rng.integers(0, n_days, size=n)
    slow = metrics.DayBlockAUC(y, score, codes, n_days)
    fast = report_test.SortedDayBlockAUC(y, score, codes, n_days)
    assert np.array_equal(slow.pairs, fast.pairs)
    assert np.array_equal(slow.late, fast.late) and np.array_equal(slow.on_time, fast.on_time)
    drawn = rng.integers(0, 3, size=n_days)
    assert fast(drawn) == slow(drawn)
    assert fast(np.ones(n_days)) == pytest.approx(metrics.roc_auc(y, score))


def test_compare3_measures_other_minus_base_on_the_same_flights():
    from src.models import report_test

    base = production.standard_frame(frame())
    base["next_label_ok"] = np.arange(len(base)) % 3 == 0
    base["y_next_dep_delay"] = base["y_dep_delay"]
    base["pred_next_delay"] = base["pred_delay"]
    other = base.copy()
    other["pred_delay"] = other["pred_delay"] + 2.0
    other["pred_next_delay"] = np.nan                          # no next-leg head
    same = report_test.compare3(base, base.sample(frac=1, random_state=0), n_boot=50)
    assert same["mae_diff"] == 0 and same["auc_diff"] == 0 and same["next_diff"] == 0
    c = report_test.compare3(base, other, n_boot=50)
    expected = metrics.mae(base["y_dep_delay"], other["pred_delay"]) - \
        metrics.mae(base["y_dep_delay"], base["pred_delay"])
    assert c["mae_diff"] == pytest.approx(expected) and c["auc_diff"] == pytest.approx(0)
    assert np.isnan(c["next_diff"])                            # only one model predicts it
    assert c["days"] == base["id_date"].nunique()


# ---- the real results (skip until the test months are scored) -----------------------------------

def _scored_or_skip() -> tuple[dict, dict, dict]:
    cfg = load_config()
    marker_path = production.results_dir(cfg) / test_scoring.MARKER_FILE
    if not marker_path.exists():
        pytest.skip("the test months have not been scored yet")
    return (cfg, json.loads(marker_path.read_text(encoding="utf-8")),
            production.read_freeze(cfg))


@pytest.mark.data
def test_every_frozen_model_was_scored_once_with_its_frozen_thresholds():
    cfg, marker, manifest = _scored_or_skip()
    assert marker["freeze_sha256"] == test_inputs.freeze_sha(cfg)
    assert production.verify_manifest(manifest) == []
    for e in manifest["models"]:
        saved = json.loads((test_scoring.test_dir(cfg, e["run"]) / "metrics.json")
                           .read_text(encoding="utf-8"))
        thresholds = (saved["thresholds"][e["model"]] if e["run"] == production.XGB_RUN
                      else saved["thresholds"])
        assert thresholds == {k: v for k, v in test_scoring.thresholds_used(e).items()}
        assert saved["run"]["scored"] >= marker["opened"]          # the marker came first
        assert saved["run"]["freeze_sha256"] == marker["freeze_sha256"]


@pytest.mark.data
def test_the_rescore_and_the_input_parity_passed():
    cfg, marker, manifest = _scored_or_skip()
    rescore = json.loads((production.results_dir(cfg) / test_scoring.RESCORE_FILE)
                         .read_text(encoding="utf-8"))
    assert rescore["passed"] and rescore["models_rescored"] == len(manifest["models"])
    assert rescore["network_max_diff_minutes"] <= test_scoring.TOLERANCE["minutes"]
    assert rescore["network_max_diff_prob"] <= test_scoring.TOLERANCE["prob"]
    exact = [r for r in rescore["models"] if r["model"] in test_scoring.EXACT_MODELS]
    assert exact and all(r["max_diff_minutes"] == 0 == r["max_diff_prob"] for r in exact)
    log = test_inputs.read_log(cfg)
    assert log["complete"] and log["parity"]["passed"] and log["frozen_inputs_unchanged"] > 0


@pytest.mark.data
def test_the_saved_test_scores_follow_from_the_saved_test_predictions():
    cfg, _, manifest = _scored_or_skip()
    for model in ("xgboost", production.AVERAGE_RUN):
        f = production.model_frame(cfg, model, subdir="test")
        run = production.XGB_RUN if model == "xgboost" else model
        saved = json.loads((test_scoring.test_dir(cfg, run) / "metrics.json")
                           .read_text(encoding="utf-8"))
        scores = saved["models"]["xgboost"] if model == "xgboost" else saved["model"]
        assert scores["mae"] == pytest.approx(metrics.mae(f["y_dep_delay"], f["pred_delay"]))
        assert scores["roc_auc"] == pytest.approx(metrics.roc_auc(f["y_dep_del15"],
                                                                  f["pred_late15"]))
