"""Tests of Phase 4 part 2: the ablation queue (src/models/ablation.py), XGBoost with compressed
embeddings (src/models/xgb_embeddings.py, boosting.FrameChunks), the average, the production
rule and the freeze manifest (src/models/production.py, src/models/report_phase4.py).

Hand-made inputs only, except the last tests (marked data: they read the real results and skip
when they are missing).
"""
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from sklearn.decomposition import PCA as SkPCA

from src.ingest.utils import load_config
from src.models import (
    ablation,
    boosting,
    data,
    fusion,
    production,
    report,
    report_phase4,
    xgb_embeddings,
)
from src.models.fusion import BLOCKS, MODALITIES, FusionSpec

CFG = {"data_dir": "Z:/no/such/folder", "results_dir": "Z:/no/such/results",
       "split": {"train": ["2024-01-01", "2025-12-31"],
                 "validation": ["2026-01-01", "2026-02-28"],
                 "test": ["2026-03-01", "2026-10-27"]}}


# ---- the queue ----------------------------------------------------------------------------------

def test_the_configurations_of_part_2():
    specs = ablation.CONFIGS
    assert len(specs) == len(set(specs)) == 19
    combos = [s for s in specs if not s.drop_sources and not s.no_destination]
    assert len(combos) == 15                                 # every non-empty subset
    assert {s.modalities for s in combos} == {
        tuple(m for m in MODALITIES if m in c) for c in
        [c for k in range(1, 5) for c in __import__("itertools").combinations(MODALITIES, k)]}
    assert FusionSpec(no_destination=True) in specs
    assert {s.drop_sources for s in specs if s.drop_sources} == {("radar",), ("text",), BLOCKS}
    assert specs[0] == FusionSpec()                         # the plan's rows first
    labels = [ablation.config_label(s) for s in specs]
    assert len(set(labels)) == len(labels)
    assert "Without radar slots" in labels and "Radar source removed" in labels
    assert "Text only" in labels and "No weather source" in labels


def test_jobs_run_seed_by_seed_with_the_right_flags():
    jobs = ablation.jobs()
    n = len(ablation.CONFIGS)
    assert [j.seed for j in jobs] == [s for s in fusion.SEEDS for _ in range(n)]
    assert len({j.run for j in jobs}) == len(jobs)
    assert jobs[0].run == "p4_cross_attention_s2026_v2"     # reused from part 1
    drop = next(j for j in jobs if j.spec == FusionSpec(drop_sources=("radar",)))
    cmd = drop.command()
    assert cmd[cmd.index("--drop-source") + 1:] == ["radar"]
    mods = cmd[cmd.index("--modalities") + 1:cmd.index("--drop-source")]
    assert mods == ["tabular", "rotation", "text"]
    assert cmd[cmd.index("--run-name") + 1] == "p4_cross_attention_drop_radar_s2026_v2"
    nodest = next(j for j in jobs if j.spec.no_destination)
    assert "--no-destination" in nodest.command()
    assert all("--eval-start" not in j.command() for j in jobs)    # validation only
    # the command rebuilds exactly the same spec and run name
    args = fusion.parse_args(drop.command()[4:])
    assert FusionSpec(tuple(args.modalities), args.no_destination,
                      tuple(args.drop_source)) == drop.spec


class _Runner:
    """Stands in for subprocess.run: writes the run's metrics.json (or fails)."""

    def __init__(self, cfg, fail=()):
        self.cfg, self.fail, self.calls = cfg, set(fail), []

    def __call__(self, cmd, **kw):
        run = cmd[cmd.index("--run-name") + 1]
        self.calls.append(run)
        if run in self.fail:
            return subprocess.CompletedProcess(cmd, 1)
        folder = Path(self.cfg["results_dir"]) / run
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps(
            {"model": {"mae": 15.0, "roc_auc": 0.8}, "next_leg": {"mae": 16.0}}))
        return subprocess.CompletedProcess(cmd, 0)


def _cfg(tmp_path) -> dict:
    return {**CFG, "results_dir": str(tmp_path / "results")}


def test_queue_skips_finished_runs_and_resumes(tmp_path):
    cfg = _cfg(tmp_path)
    done = Path(cfg["results_dir"]) / "p4_cross_attention_s2026_v2"
    done.mkdir(parents=True)
    (done / "metrics.json").write_text("{}")
    runner = _Runner(cfg)
    ablation.run_queue(cfg, (2026,), check=False, runner=runner, log=lambda _: None)
    assert runner.calls == [j.run for j in ablation.jobs((2026,))][1:]
    state = json.loads((ablation.queue_dir(cfg) / "phase4_part2.json").read_text())
    assert all(state["jobs"][r]["status"] == "done" for r in runner.calls)
    again = _Runner(cfg)
    ablation.run_queue(cfg, (2026,), check=False, runner=again, log=lambda _: None)
    assert again.calls == []                                 # everything done: nothing re-run


def test_queue_stops_on_the_stop_file_and_after_two_failures(tmp_path):
    cfg = _cfg(tmp_path)
    folder = ablation.queue_dir(cfg)
    folder.mkdir(parents=True)
    (folder / "STOP").write_text("")
    runner = _Runner(cfg)
    ablation.run_queue(cfg, (2026,), check=False, runner=runner, log=lambda _: None)
    assert runner.calls == [] and not (folder / "STOP").exists()
    runs = [j.run for j in ablation.jobs((2026,))]
    failing = _Runner(cfg, fail=runs[1:3])
    ablation.run_queue(cfg, (2026,), check=False, runner=failing, log=lambda _: None)
    assert failing.calls == runs[:3]                         # 1 done, then 2 failures: stop


# ---- PCA and compressed inputs ------------------------------------------------------------------

def test_pca_is_exact_and_its_signs_are_fixed():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(400, 3)) @ rng.normal(size=(3, 12)) + rng.normal(0, 0.1, (400, 12))
    pca = xgb_embeddings.Pca.fit(x.astype(np.float32), np.arange(400), k=3, chunk=64)
    sk = SkPCA(3).fit(x.astype(np.float32))
    for mine, theirs in zip(pca.components, sk.components_, strict=True):
        assert abs(abs(mine @ theirs) - 1) < 1e-6           # same direction, up to the sign
        assert mine[np.abs(mine).argmax()] > 0              # sign rule: largest entry positive
    assert np.allclose(pca.explained, sk.explained_variance_ratio_, atol=1e-6)
    out = pca.transform(x, chunk=50)
    assert out.dtype == np.float32
    assert np.allclose(out, (x - pca.mean) @ pca.components.T, atol=1e-4)
    with pytest.raises(ValueError):
        xgb_embeddings.Pca.fit(x, np.arange(3), k=3)


def test_pca_is_fitted_on_the_units_of_training_flights_only():
    flights = pa.table({
        "id_flight_key": ["t1", "t2", "t3", "v1"],
        "o_metar": ["u1", "u2", None, "u9"],
        "d_metar": ["u2", "u3", "u1", "u9"]})
    distinct = xgb_embeddings.distinct_training_units(flights, np.array(["t1", "t2", "t3"]),
                                                      ["o_metar", "d_metar"])
    assert sorted(distinct.to_pylist()) == ["u1", "u2", "u3"]   # each once, no NULL, no u9
    unit_keys = pa.array(["u1", "u2", "u3", "u9"], type=pa.large_string())
    rows_of_unit = np.array([0, 1, 1, 2])          # u2 and u3 share a cached text (row 1)
    matrix = np.array([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0], [1e6, 1e6, 1e6]], dtype=np.float32)
    rows = fusion.unit_rows(distinct, unit_keys, rows_of_unit, "metar")
    assert sorted(rows.tolist()) == [0, 1, 1]      # one row per UNIT (shared rows repeat)
    pca = xgb_embeddings.Pca.fit(matrix, np.r_[rows, rows], k=1)
    assert np.allclose(pca.mean, matrix[[0, 1, 1]].mean(axis=0))   # the validation unit is out
    assert np.abs(pca.mean).max() < 10


def test_a_missing_slot_gets_nan_components():
    comps = np.arange(12, dtype=np.float32).reshape(4, 3)
    out = xgb_embeddings.slot_components(np.array([2, -1, 0, -1]), comps)
    assert np.isnan(out[[1, 3]]).all()
    assert np.array_equal(out[[0, 2]], comps[[2, 0]])


def test_compressed_input_names():
    names = xgb_embeddings.PCA_FEATURES
    assert len(names) == len(set(names)) == 6 * 16 == 96
    assert names[0] == "x_pca_o_metar_01" and names[-1] == "x_pca_d_radar_16"
    data.check_inputs(names)                     # inputs by the allowlist rules (x_, no label)
    assert not set(names) & set(data.FEATURES)


def test_chunked_training_matrix_gives_the_same_model():
    rng = np.random.default_rng(0)
    n = 3000
    rows = pd.DataFrame({"a": rng.normal(size=n).astype("float32"),
                         "c": pd.Categorical(rng.choice(["x", "y", "z"], n))})
    extra = rng.normal(size=(n, 2)).astype("float32")
    extra[rng.random(n) < 0.2] = np.nan
    rows["y"] = (3 * rows["a"] + 2 * np.nan_to_num(extra[:, 0]) + 5 * (rows["c"] == "y")
                 + rng.normal(size=n)).astype("float32")
    task = boosting.Task("y", "reg:absoluteerror", "mae", False, 0.01, "label_ok")
    params = {**boosting.BASE_PARAMS, "max_depth": 4}
    train, ev = np.arange(2400), np.arange(2400, n)
    frame = boosting.inputs_frame
    names = ["e1", "e2"]
    chunks = boosting.FrameChunks(rows, ["a", "c"], extra, names, "y", train, 500)
    m1 = boosting.fit_chunks(chunks, task, params, frame(rows, ["a", "c"], extra, names, ev),
                             rows["y"].to_numpy()[ev])
    m2 = boosting.fit(frame(rows, ["a", "c"], extra, names, train), rows["y"].to_numpy()[train],
                      task, params, eval_x=frame(rows, ["a", "c"], extra, names, ev),
                      eval_y=rows["y"].to_numpy()[ev])
    x = frame(rows, ["a", "c"], extra, names, ev)
    assert np.allclose(boosting.predict(m1, x), boosting.predict(m2, x), atol=1e-5)
    assert list(x.columns) == ["a", "c", "e1", "e2"]


def test_xgb_embeddings_never_reads_a_test_month(monkeypatch):
    monkeypatch.setattr(fusion, "default_windows",
                        lambda cfg: (("2024-01", "2025-12"), ("2026-03", "2026-04")))
    with pytest.raises(data.TestSetLocked):
        xgb_embeddings.train_xgb_embeddings(CFG)


# ---- the average --------------------------------------------------------------------------------

def _frame(keys, minutes, chance, nxt, days=None) -> pd.DataFrame:
    n = len(keys)
    return pd.DataFrame({"id_flight_key": keys,
                         "id_date": days if days is not None else pd.Timestamp("2026-01-05"),
                         "y_dep_delay": np.zeros(n), "y_dep_del15": np.zeros(n),
                         "pred_delay": minutes, "pred_late15": chance, "pred_next_delay": nxt})


def test_the_average_is_the_mean_of_the_two_models_flight_by_flight():
    xgb = _frame(["a", "b", "c"], [10.0, 0.0, 4.0], [0.2, 0.4, 0.6], [5.0, np.nan, 1.0])
    net = _frame(["c", "a", "b"], [2.0, 20.0, 6.0], [0.0, 0.4, 0.2], [3.0, 7.0, 9.0])
    avg = production.average_frames(xgb, net)
    assert avg["id_flight_key"].tolist() == ["a", "b", "c"]
    assert np.allclose(avg["pred_delay"], [15.0, 3.0, 3.0])
    assert np.allclose(avg["pred_late15"], [0.3, 0.3, 0.3])
    assert np.isnan(avg["pred_next_delay"][1]) and np.allclose(avg["pred_next_delay"][[0, 2]],
                                                               [6.0, 2.0])
    with pytest.raises(ValueError, match="same validation flights"):
        production.average_frames(xgb, net.iloc[:2])
    with pytest.raises(ValueError, match="add up to 1"):
        production.average_frames(xgb, net, {"xgboost": 0.6, "fusion": 0.6})
    assert production.WEIGHTS == {"xgboost": 0.5, "fusion": 0.5}


# ---- the production rule and "meaningful" -------------------------------------------------------

def _c(diff, low, high):
    return {"mae_diff": diff, "mae_interval": (low, high), "auc_diff": 0.0,
            "auc_interval": (0.0, 0.0), "days": 59, "n_boot": 1000}


@pytest.mark.parametrize(("highs", "expected"), [
    ({"f": 0.01, "e": 0.02, "a": 0.001}, "xgboost"),
    ({"f": -0.01, "e": 0.02, "a": 0.001}, "f"),
    ({"f": -0.01, "e": 0.02, "a": -0.001}, "a"),             # both pass: lower MAE (a) wins
])
def test_production_rule_applied_by_code(highs, expected):
    comparisons = {run: _c(high - 0.05, high - 0.1, high) for run, high in highs.items()}
    maes = {"xgboost": 15.2, "f": 15.05, "e": 15.1, "a": 14.9}
    chosen, passed = report_phase4.choose_production(comparisons, maes)
    assert chosen == expected
    assert passed == [r for r, h in highs.items() if h < 0]


def test_production_rule_text_must_match_the_code():
    rule = report.decision_rule(report.LEARNING_LOG, topic=report.FUSION_RULE_TOPIC)
    report_phase4.check_production_rule_text(rule)          # the written rule names it all
    with pytest.raises(ValueError, match="production"):
        report_phase4.check_production_rule_text("XGBoost stays unless something is better")


@pytest.mark.parametrize(("diff", "low", "high", "spread", "expected"), [
    (0.10, 0.05, 0.15, 0.03, True),          # worse, beyond the luck of days and of seeds
    (-0.10, -0.15, -0.05, 0.03, True),       # better, same
    (0.02, 0.01, 0.03, 0.03, False),         # interval excludes 0 but smaller than the spread
    (0.10, -0.01, 0.20, 0.03, False),        # interval contains 0
])
def test_meaningful_needs_the_interval_and_the_seed_spread(diff, low, high, spread, expected):
    assert report_phase4.is_meaningful(_c(diff, low, high), spread) is expected


def test_compare_frames_matches_the_plain_differences():
    rng = np.random.default_rng(0)
    days = pd.to_datetime("2026-01-01") + pd.to_timedelta(np.repeat(np.arange(10), 30), "D")
    keys = [f"k{i}" for i in range(300)]
    y = rng.normal(10, 20, 300)
    a = _frame(keys, y + rng.normal(0, 5, 300), rng.random(300), np.nan, days)
    b = _frame(keys, y + rng.normal(0, 3, 300), rng.random(300), np.nan, days)
    for f in (a, b):
        f["y_dep_delay"], f["y_dep_del15"] = y, (y >= 15).astype(float)
    c = report_phase4.compare_frames(a, b.sample(frac=1, random_state=1), n_boot=200)
    plain = np.abs(y - b["pred_delay"]).mean() - np.abs(y - a["pred_delay"]).mean()
    assert np.isclose(c["mae_diff"], plain) and c["days"] == 10
    assert c["mae_interval"][0] <= c["mae_diff"] <= c["mae_interval"][1]


# ---- the freeze ---------------------------------------------------------------------------------

def test_freeze_manifest_files_and_hashes(tmp_path):
    first, second = tmp_path / "model.pt", tmp_path / "settings.json"
    first.write_bytes(b"weights")
    second.write_text("{}")
    manifest = {"models": [{"run": "r", "files": {"model.pt": production.file_record(first),
                                                  "settings.json": production.file_record(
                                                      second)}}],
                "encoders": {}}
    assert manifest["models"][0]["files"]["model.pt"]["bytes"] == 7
    assert production.verify_manifest(manifest) == []
    first.write_bytes(b"changed weights")
    second.unlink()
    problems = production.verify_manifest(manifest)
    assert any(p.startswith("changed") for p in problems)
    assert any(p.startswith("missing") for p in problems)
    with pytest.raises(FileNotFoundError):
        production.file_record(tmp_path / "nope.pt")


def _entry(run, family="phase4_fusion", production_=False, model="fusion"):
    return {"run": run, "family": family, "model": model, "production": production_}


def test_freeze_refuses_summer_superseded_duplicate_runs_and_two_productions():
    ok = [_entry("p4_cross_attention_s2026_v2"), _entry(production.XGB_RUN, "phase2", True,
                                                        "xgboost")]
    production.check_frozen_entries(ok)
    for bad in ([*ok, _entry("p4_late_s2026")],                         # first dropout version
                [*ok, _entry("p3_text_decoded_summer", "phase3", model="unimodal")],
                [*ok, _entry("p4_cross_attention_s2026_v2")],           # listed twice
                [ok[0], _entry(production.XGB_RUN, "phase2", False, "xgboost")]):  # none
        with pytest.raises(ValueError):
            production.check_frozen_entries(bad)


def test_freeze_needs_every_run_and_validation_scores_only(tmp_path):
    cfg = _cfg(tmp_path)
    with pytest.raises(FileNotFoundError, match="fusion runs are not finished"):
        production.freeze(cfg)
    folder = Path(cfg["results_dir"]) / "p3_x"
    folder.mkdir(parents=True)
    (folder / "metrics.json").write_text(json.dumps({"run": {"evaluate": ["2026-03",
                                                                          "2026-04"]}}))
    with pytest.raises(ValueError, match="validation months"):
        production.check_validation_only(cfg, "p3_x")
    (folder / "metrics.json").write_text(json.dumps({"run": {"evaluate": ["2026-01",
                                                                          "2026-02"]}}))
    production.check_validation_only(cfg, "p3_x")


def test_every_v2_fusion_run_is_expected_in_the_freeze():
    runs = production.expected_fusion_runs()
    assert len(runs) == len(set(runs)) == 9 + 3 * 19 - 3    # part-1 runs + part 2 (3 reused)
    assert all(r.endswith("_v2") for r in runs)
    assert "p4_late_s2027_v2" in runs and "p4_cross_attention_drop_text+radar_s2028_v2" in runs


# ---- real results (data) ------------------------------------------------------------------------

def _real_freeze():
    try:
        cfg = load_config()
        return cfg, production.read_freeze(cfg)
    except (FileNotFoundError, KeyError):
        pytest.skip("no freeze manifest yet")


@pytest.mark.data
def test_real_freeze_manifest_files_exist_and_hashes_match():
    _, manifest = _real_freeze()
    assert production.verify_manifest(manifest) == []
    production.check_frozen_entries(manifest["models"])
    fusion_runs = {e["run"] for e in manifest["models"] if e["family"] == "phase4_fusion"}
    assert fusion_runs == set(production.expected_fusion_runs())


@pytest.mark.data
def test_real_frozen_models_were_scored_on_validation_only():
    cfg, manifest = _real_freeze()
    months = data.split_months(cfg, "validation")
    for run in {e["run"] for e in manifest["models"]}:
        info = json.loads((Path(cfg["results_dir"]) / run / "metrics.json").read_text(
            encoding="utf-8"))["run"]
        assert (info["evaluate"][0], info["evaluate"][-1]) == (months[0], months[-1]), run
        thresholds = next(e["thresholds"] for e in manifest["models"] if e["run"] == run)
        assert thresholds["best_f1"] is not None and thresholds["cheapest_cost"] is not None
