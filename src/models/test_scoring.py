"""Phase 4 part 3, steps 2-3: every frozen model scored through ONE scoring path, first on
validation (to prove that the path reproduces the frozen predictions), then once on the test
months. Nothing is retrained, tuned or chosen here.

Every model of <results_dir>/phase4_freeze.json, from its saved files only:
- Phase 2 (main_2024_2025): the constant, the two naive rules, XGBoost (minutes, chance of 15+
  min, next leg) with the training category levels it saved;
- XGBoost + compressed embeddings: its saved PCA applied to every row of the window's cache
  tables (in file order, as when it was trained), then its three saved models;
- the 12 Phase 3 networks and the 63 fusion runs: their fitted preprocessing (inputs.json), their
  weights (model.pt), the frozen embedding tables;
- the average of XGBoost and the fusion: the fixed 0.5 / 0.5 average of those two models.
A Window holds what the models of one evaluation window share: its label_ok rows (read month by
month), its rotation sequences, and each frozen embedding table restricted to the units its
flights use (the vectors gathered per flight are the same, so are the predictions).

rescore (validation): each model is re-scored and compared with its saved validation
predictions. XGBoost and the rules must be identical; a network may differ by GPU rounding only
(at most TOLERANCE: 0.001 min, 0.0001 in chance); otherwise the step stops. Writes
<results_dir>/phase4_validation_rescore.json with the SHA-256 of the freeze and of the scoring
code.

score (test months): needs the test inputs (python -m src.models.test_inputs) and a passed
re-score made with the same freeze and the same scoring code. Writes the one-time marker
<results_dir>/phase4_test_opened.json BEFORE the first test row is read, then, per frozen run,
<results_dir>/<run>/test/ (predictions + metrics at the FROZEN thresholds) and one MLflow run per
model tagged test (experiment phase4_test). A second run only finishes the models still missing
after a crash: a finished model's test results are never overwritten.

Usage (repo root, inside the venv):
    python -m src.models.test_scoring rescore
    python -m src.models.test_scoring score
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
import xgboost as xgb

from src.ingest.utils import REPO_ROOT, load_config
from src.models import (
    boosting,
    data,
    embed,
    fusion,
    metrics,
    neural,
    production,
    radar_cnn,
    rotation,
    rules,
    test_inputs,
    units,
    xgb_embeddings,
)
from src.models.tabular import TabularPrep
from src.models.tracking import mlflow_setup, results_dir, run_dir
from src.models.train_baselines import KEYS, _finite, group_metrics, say, score_metrics, to_json
from src.models.train_unimodal import GRU_HIDDEN
from src.transform.silver_io import Timer, months_between

EXPERIMENT = "phase4_test"
MARKER_FILE = "phase4_test_opened.json"
RESCORE_FILE = "phase4_validation_rescore.json"
WINDOW_FILE = "phase4_test_window.json"
TEST_SUBDIR = "test"
TOLERANCE = {"minutes": 1e-3, "prob": 1e-4}            # networks only; the rest is identical
EXACT_MODELS = ("constant", "naive_upstream", "naive_buffer", "xgboost", "xgboost_embeddings")
PROBABILITY_COLUMNS = ("pred_late15", "pred_constant_late", "pred_xgb_late15")
TABLE_SLOTS = {"metar": ("o_metar", "d_metar"), "taf": ("o_taf", "d_taf"),
               "radar": ("o_radar", "d_radar")}
FUSION_SOURCES = {"metar": fusion.TEXT_FORM, "taf": fusion.TEXT_FORM,
                  "radar": fusion.RADAR_ENCODER}
# Phase 2 model -> (its columns in predictions.parquet, its columns in next_predictions.parquet)
PHASE2_COLUMNS = {"constant": (["pred_constant_delay", "pred_constant_late"],
                               ["pred_next_constant"]),
                  "naive_upstream": (["pred_naive_upstream"], []),
                  "naive_buffer": (["pred_naive_buffer"], []),
                  "xgboost": (["pred_xgb_delay", "pred_xgb_late15"], ["pred_next_xgb"])}
# the code a score depends on: the re-score is valid only while these files are unchanged
SCORING_CODE = ("src/models/test_scoring.py", "src/models/test_inputs.py",
                "src/models/fusion.py", "src/models/neural.py", "src/models/tabular.py",
                "src/models/rotation.py", "src/models/boosting.py", "src/models/rules.py",
                "src/models/embed.py", "src/models/units.py", "src/models/data.py",
                "src/models/production.py", "src/models/xgb_embeddings.py",
                "src/models/metrics.py", "src/models/train_baselines.py",
                "src/models/train_unimodal.py", "src/features/radar_image.py",
                "src/features/weather_text.py")


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def scoring_code_sha() -> dict:
    return {f: hashlib.sha256((REPO_ROOT / f).read_bytes()).hexdigest() for f in SCORING_CODE}


def code_changed_since_freeze(manifest: dict) -> list[str]:
    """Code files whose SHA-256 differs from the freeze record (or that are new)."""
    now, frozen = production.code_records(), manifest.get("code_sha256", {})
    return sorted(f for f in now if frozen.get(f) != now[f])


# ---- what the models of one window share --------------------------------------------------------

def subset_table(keys: pa.Array, rows_of_unit: np.ndarray, matrix: np.ndarray,
                 needed: pa.Array) -> tuple[pa.Array, np.ndarray, np.ndarray]:
    """The rows of an embedding table that the units `needed` point to, renumbered: (unit keys
    = needed, row of each unit in the new matrix, new matrix). The vectors are unchanged, so a
    flight gathers exactly what it gathered from the full table. Stops if a needed unit has no
    cached embedding."""
    needed = needed.cast(pa.large_string())
    pos = pc.index_in(needed, value_set=keys.cast(pa.large_string()))
    if pos.null_count:
        raise ValueError(f"{pos.null_count:,} units have no cached embedding")
    kept, new_rows = np.unique(rows_of_unit[pos.to_numpy()], return_inverse=True)
    return needed, new_rows.astype(np.int64), np.ascontiguousarray(matrix[kept])


@dataclass
class Window:
    """One evaluation window: validation (the frozen inputs) or the test months (the inputs of
    src/models/test_inputs.py)."""
    split: str
    cfg: dict                       # Gold, results, frozen models
    inputs_cfg: dict                # where this window's units, caches and rotation legs are
    months: tuple[str, str]
    allow_test: bool
    rows: pd.DataFrame              # label_ok rows: every input, labels, label filters, META
    dev: torch.device
    keys: np.ndarray = field(init=False)
    _seq: dict = field(default_factory=dict)
    _tables: dict = field(default_factory=dict)
    _slot_rows: dict = field(default_factory=dict)
    _units: pa.Table | None = None

    def __post_init__(self):
        self.keys = self.rows["id_flight_key"].to_numpy(dtype=object)

    def units_table(self) -> pa.Table:
        """id_flight_key + the 6 unit slots of the window's flights, in the window's row order."""
        if self._units is None:
            path = units.units_dir(self.inputs_cfg) / "flight_units.parquet"
            position = fusion.flight_positions(
                pq.read_table(path, columns=["id_flight_key"]).column("id_flight_key"), self.keys)
            columns = {"id_flight_key": pa.array(self.keys, type=pa.large_string())}
            for slot in units.SLOTS:
                columns[slot] = pq.read_table(path, columns=[slot]).column(slot).take(position)
                fusion.release_memory()
            self._units = pa.table(columns)
        return self._units

    def needed_units(self, table: str) -> pa.Array:
        t = self.units_table()
        parts = [fusion._chunked(t[s]).combine_chunks().cast(pa.large_string())
                 for s in TABLE_SLOTS[table]]
        return pc.unique(pa.concat_arrays(parts).drop_null())

    def radar_months(self) -> set[str]:
        """Months whose radar parts can hold a unit of the window (a frame up to a day before
        the first flight, T_pred inside the last month)."""
        first = (pd.Period(self.months[0], "M") - 1).strftime("%Y-%m")
        last = (pd.Period(self.months[1], "M") + 1).strftime("%Y-%m")
        return set(months_between(first, last))

    def full_table(self, name: str, source: str, months_only: bool = False
                   ) -> tuple[pa.Array, np.ndarray, np.ndarray]:
        """(unit keys, row of each unit, float16 matrix) of one cache of the window's input
        folder, every row in file order: 'metar' / 'taf' with a text form, 'radar' with an
        encoder (months_only: only the radar parts of radar_months)."""
        if name in ("metar", "taf"):
            row_of_unit, matrix = embed.text_table(self.inputs_cfg, name, source)
            keys = pa.array(row_of_unit.index.to_numpy(dtype=object), type=pa.large_string())
            return keys, row_of_unit.to_numpy(dtype=np.int64), matrix
        files = sorted(embed.radar_cache_dir(self.inputs_cfg, source).glob("part_*.parquet"))
        if months_only:
            files = [f for f in files if f.stem[5:].replace("_", "-") in self.radar_months()]
        keys, matrix = embed.read_embeddings(files, "unit_key")
        return pa.array(keys, type=pa.large_string()), np.arange(len(keys)), matrix

    def table(self, name: str, source: str) -> tuple[pa.Array, np.ndarray, torch.Tensor]:
        """One frozen table restricted to the units of the window's flights, on the device."""
        if (name, source) not in self._tables:
            full = self.full_table(name, source, months_only=True)
            keys, rows_of_unit, matrix = subset_table(*full, self.needed_units(name))
            del full
            self._tables[(name, source)] = (keys, rows_of_unit, fusion.to_device(matrix, self.dev))
            fusion.release_memory()
        return self._tables[(name, source)]

    def keep_tables(self, keep) -> None:
        """Free the device tables not in `keep` ((name, source) pairs)."""
        for key in [k for k in self._tables if k not in set(keep)]:
            del self._tables[key]
        self._slot_rows = {k: v for k, v in self._slot_rows.items() if set(k[1]) <= set(keep)}
        if self.dev.type == "cuda":
            torch.cuda.empty_cache()

    def slot_rows(self, slots, sources: dict) -> tuple[np.ndarray, dict]:
        """((n, n_slots) row of each flight's unit in its table, -1 = masked; {table: tensor})."""
        tables = sorted({t for _, t in slots})
        used = tuple((t, sources[t]) for t in tables)
        tensors, maps = {}, {}
        for t in tables:
            k, r, tensor = self.table(t, sources[t])
            maps[t], tensors[t] = (k, r), tensor
        key = (tuple(slots), used)
        if key not in self._slot_rows:
            self._slot_rows[key] = fusion.slot_rows(self.units_table(), self.keys,
                                                    [(s, t, "") for s, t in slots], maps)
        return self._slot_rows[key], tensors

    def sequences(self, prep: rotation.SequencePrep):
        """(numbers, codes, lengths) of the window's flights for one fitted SequencePrep."""
        key = json.dumps(prep.to_dict(), sort_keys=True)
        if key not in self._seq:
            self._seq[key] = fusion.sequence_arrays(self.inputs_cfg, prep, self.keys,
                                                    self.months, allow_test=self.allow_test)
        return self._seq[key]


def validation_window(cfg: dict) -> Window:
    months = data.split_months(cfg, "validation")
    window = (months[0], months[-1])
    return Window("validation", cfg, cfg, window, False, fusion.read_rows(cfg, window, True),
                  neural.device())


def test_window(cfg: dict) -> Window:
    """The test months: the only reader of test rows (allow_test), called after the marker."""
    months = test_inputs.test_months(cfg)
    window = (months[0], months[-1])
    rows = fusion.read_rows(cfg, window, True, allow_test=True)
    return Window("test", cfg, test_inputs.test_cfg(cfg), window, True, rows, neural.device())


# ---- one scored run -----------------------------------------------------------------------------

@dataclass
class Scored:
    run: str
    frames: dict                    # model -> standard frame (production.standard_frame layout)
    files: dict                     # file name -> table saved under <run>/test/
    checks: dict = field(default_factory=dict)


def load_booster(folder: Path, task: str) -> xgb.Booster:
    model = xgb.Booster()
    model.load_model(str(folder / "models" / f"{task}.ubj"))
    return model


def next_constant(cfg: dict) -> float:
    """The constant model's next-leg prediction (training median of the next-leg delays), as
    saved with its validation predictions."""
    values = pd.read_parquet(run_dir(cfg, production.XGB_RUN) / "next_predictions.parquet",
                             columns=["pred_next_constant"])["pred_next_constant"]
    if values.nunique() != 1:
        raise ValueError("the constant next-leg prediction is not one value")
    return float(values.iloc[0])


def score_phase2(win: Window) -> Scored:
    """The constant, the two naive rules and XGBoost of main_2024_2025."""
    folder = run_dir(win.cfg, production.XGB_RUN)
    inputs, saved = read_json(folder / "inputs.json"), read_json(folder / "metrics.json")
    rows = data.apply_categories(win.rows, inputs["categories"])
    preds = rows[KEYS + fusion.LABEL_COLS].copy()
    preds["pred_constant_delay"] = saved["constants"]["median_delay_min"]
    preds["pred_constant_late"] = saved["constants"]["late_rate"]
    preds["pred_naive_upstream"] = rules.upstream_delay(rows)
    preds["pred_naive_buffer"] = rules.upstream_with_buffer(rows)
    for task, column in (("delay", "pred_xgb_delay"), ("late15", "pred_xgb_late15")):
        preds[column] = boosting.predict(load_booster(folder, task),
                                         rows[inputs["features_per_model"][task]])
    ok = rows["next_label_ok"].to_numpy(dtype=bool)
    nxt = rows.loc[ok, KEYS + ["y_next_dep_delay", "y_next_dep_del15"]].copy()
    nxt["pred_next_constant"] = next_constant(win.cfg)
    nxt["pred_next_xgb"] = boosting.predict(
        load_booster(folder, "next_delay"),
        rows.loc[ok, inputs["features_per_model"]["next_delay"]])
    frames = {m: production.phase2_frame(preds, nxt, m) for m in production.PHASE2_MODELS}
    return Scored(production.XGB_RUN, frames,
                  {"predictions.parquet": preds, "next_predictions.parquet": nxt},
                  {"unseen_levels": data.unseen_levels(win.rows, inputs["categories"])})


def score_xgb_embeddings(win: Window) -> Scored:
    """XGBoost + compressed embeddings: the saved PCA of each table applied to EVERY row of the
    window's cache table (file order, chunks of 200,000 rows: the computation of the training
    run), each flight's slots gathered, then the three saved models."""
    folder = run_dir(win.cfg, xgb_embeddings.RUN)
    inputs = read_json(folder / "inputs.json")
    rows = data.apply_categories(win.rows, inputs["categories"])
    saved = np.load(folder / "pca.npz")
    names = xgb_embeddings.PCA_FEATURES
    block = np.full((len(rows), len(names)), np.nan, dtype=np.float32)
    for table in xgb_embeddings.TABLES:
        keys, rows_of_unit, matrix = win.full_table(table, FUSION_SOURCES[table])
        pca = xgb_embeddings.Pca(saved[f"{table}_mean"], saved[f"{table}_components"],
                                 np.array([]), 0)
        comps = pca.transform(matrix)
        slots = [(s, t, "") for s, t in xgb_embeddings.SLOTS if t == table]
        index = fusion.slot_rows(win.units_table(), win.keys, slots,
                                 {table: (keys, rows_of_unit)})
        for j, (slot, _, _) in enumerate(slots):
            start = names.index(xgb_embeddings.pca_names(slot)[0])
            block[:, start:start + xgb_embeddings.N_COMPONENTS] = \
                xgb_embeddings.slot_components(index[:, j], comps)
        del keys, rows_of_unit, matrix, comps
        fusion.release_memory()
    preds = rows[KEYS + fusion.LABEL_COLS + fusion.NEXT_COLS].copy()
    everything = np.arange(len(rows))
    for task, column in xgb_embeddings.TASK_COLUMNS.items():
        base = [c for c in inputs["features_per_model"][task] if c not in names]
        x = boosting.inputs_frame(rows, base, block, names, everything)
        preds[column] = boosting.predict(load_booster(folder, task), x)
    return Scored(xgb_embeddings.RUN, {"xgboost_embeddings": production.standard_frame(preds)},
                  {"predictions.parquet": preds})


def _load_state(net: torch.nn.Module, path: Path, dev: torch.device) -> torch.nn.Module:
    net.load_state_dict(torch.load(path, map_location="cpu"))
    return net.to(dev)


def score_unimodal(win: Window, run: str) -> Scored:
    """One Phase 3 network: its fitted preprocessing and weights, the frozen table of its text
    form or radar encoder."""
    folder = run_dir(win.cfg, run)
    settings, inputs = read_json(folder / "settings.json"), read_json(folder / "inputs.json")
    prep = TabularPrep.from_dict(inputs["prep"]) if inputs["prep"] else None
    slots = [(s["slot"], s["table"]) for s in inputs["slots"]]
    sources = {"metar": settings.get("representation"), "taf": settings.get("representation"),
               "radar": settings.get("encoder")}
    slot_index, tensors = win.slot_rows(slots, sources) if slots else (None, {})
    seq, sequence = (None, None, None), None
    if inputs.get("sequence"):
        seq_prep = rotation.SequencePrep(**inputs["sequence"]["prep"])
        seq = win.sequences(seq_prep)
        sequence = neural.RotationEncoder(len(seq_prep.numeric_names), seq_prep.n_statuses,
                                          seq_prep.n_airports, hidden=GRU_HIDDEN)
    arrays = neural.Arrays(
        y_delay=win.rows["y_dep_delay"].to_numpy(np.float32),
        y_late=win.rows["y_dep_del15"].to_numpy(np.float32),
        numbers=prep.numbers(win.rows) if prep is not None and prep.numeric else None,
        codes=prep.codes(win.rows) if prep is not None and prep.categorical else None,
        slot_index=slot_index, slot_table=[t for _, t in slots],
        seq_numbers=seq[0], seq_codes=seq[1], seq_len=seq[2])
    hp, c = settings["params"], settings["constants"]
    net = neural.UnimodalNet(
        n_numbers=0 if arrays.numbers is None else arrays.numbers.shape[1],
        cardinalities=prep.cardinalities if prep else (),
        slot_dims=[int(tensors[t].shape[1]) for _, t in slots], hidden=tuple(hp["hidden"]),
        dropout=hp["dropout"], median=c["median_delay_min"], late_rate=c["late_rate"],
        sequence=sequence)
    net = _load_state(net, folder / "model.pt", win.dev)
    minutes, prob = neural.predict(net, arrays, neural.Tables(tensors, win.dev) if tensors
                                   else None, win.dev)
    preds = win.rows[KEYS + fusion.LABEL_COLS].copy()
    preds["pred_delay"], preds["pred_late15"] = minutes, prob
    return Scored(run, {"unimodal": production.standard_frame(preds)},
                  {"predictions.parquet": preds})


def score_fusion(win: Window, run: str) -> Scored:
    """One fusion run: its fitted preprocessing, its spec, its weights (modality dropout off)."""
    folder = run_dir(win.cfg, run)
    settings, inputs = read_json(folder / "settings.json"), read_json(folder / "inputs.json")
    spec = fusion.spec_of(settings)
    tab_prep = TabularPrep.from_dict(inputs["prep"]) if inputs["prep"] else None
    seq_prep = (rotation.SequencePrep(**inputs["sequence"]["prep"]) if inputs["sequence"]
                else None)
    arrays = fusion.base_arrays(win.rows, tab_prep)
    if seq_prep is not None:
        arrays.seq_numbers, arrays.seq_codes, arrays.seq_len = win.sequences(seq_prep)
    tensors = {}
    if spec.slots:
        slots = [(s, t) for s, t, _ in spec.slots]
        arrays.slot_index, tensors = win.slot_rows(slots, FUSION_SOURCES)
        arrays.slot_table = [t for _, t in slots]
    prepared = fusion.Prepared(train=None, evaluate=arrays, preds=None, tables=tensors,
                               tab_prep=tab_prep, seq_prep=seq_prep,
                               features=inputs["features"], constant=inputs["dropped_constant"],
                               constants=settings["constants"])
    net = _load_state(fusion.build_net(settings["arch"], spec, prepared, settings["params"]),
                      folder / "model.pt", win.dev)
    out = fusion.predict(net, arrays, neural.Tables(tensors, win.dev) if tensors else None,
                         win.dev)
    preds = win.rows[KEYS + fusion.LABEL_COLS + fusion.NEXT_COLS].copy()
    preds["pred_delay"], preds["pred_late15"] = out["minutes"], out["prob"]
    preds["pred_next_delay"] = out["next"]
    return Scored(run, {"fusion": production.standard_frame(preds)},
                  {"predictions.parquet": preds})


def score_average(win: Window, frames: dict) -> Scored:
    """The fixed equal-weight average of XGBoost and the fusion (the production model)."""
    settings = read_json(run_dir(win.cfg, production.AVERAGE_RUN) / "settings.json")
    if settings["weights"] != production.WEIGHTS:
        raise ValueError("the frozen average has other weights than production.WEIGHTS")
    preds = production.average_frames(frames[(production.XGB_RUN, "xgboost")],
                                      frames[(production.FUSION_RUN, "fusion")])
    return Scored(production.AVERAGE_RUN, {"average": production.standard_frame(preds)},
                  {"predictions.parquet": preds})


# ---- the order of the work ----------------------------------------------------------------------

def rank(entry: dict) -> int:
    """Scoring order: Phase 2, XGBoost + embeddings, Phase 3, fusion, then the average (it needs
    the scores of XGBoost and of the fusion)."""
    if entry["model"] == "average":
        return 4
    return {"phase2": 0, "phase4_production": 1, "phase3": 2, "phase4_fusion": 3}[entry["family"]]


def work_units(manifest: dict) -> list[dict]:
    """[{'run', 'entries'}] in scoring order: one unit per run folder (the 4 Phase 2 models
    share main_2024_2025)."""
    by_run: dict[str, list[dict]] = {}
    for e in manifest["models"]:
        by_run.setdefault(e["run"], []).append(e)
    order = sorted(by_run.items(), key=lambda kv: (min(rank(e) for e in kv[1]),
                                                   [x["run"] for x in manifest["models"]]
                                                   .index(kv[0])))
    return [{"run": run, "entries": entries} for run, entries in order]


def score_unit(win: Window, unit: dict, frames: dict) -> Scored:
    model = unit["entries"][0]["model"]
    if unit["run"] == production.XGB_RUN:
        return score_phase2(win)
    if model == "xgboost_embeddings":
        return score_xgb_embeddings(win)
    if model == "unimodal":
        scored = score_unimodal(win, unit["run"])
        win.keep_tables(FUSION_SOURCES.items())          # rare tables off the device
        return scored
    if model == "fusion":
        return score_fusion(win, unit["run"])
    if model == "average":
        return score_average(win, frames)
    raise ValueError(f"unknown model {model!r} of {unit['run']}")


NEEDED_BY_AVERAGE = {(production.XGB_RUN, "xgboost"), (production.FUSION_RUN, "fusion")}


# ---- step 2: the validation re-score ------------------------------------------------------------

def max_differences(saved: pd.DataFrame, fresh: pd.DataFrame, columns) -> dict:
    """{column: largest |saved - fresh|} on the same flights (aligned by key); a value missing
    in one table only counts as an infinite difference."""
    s, f = saved.set_index("id_flight_key"), fresh.set_index("id_flight_key")
    if len(s) != len(f) or not s.index.is_unique or not f.index.isin(s.index).all():
        raise ValueError("the re-scored flights are not the saved flights")
    s = s.loc[f.index]
    out = {}
    for col in columns:
        a, b = s[col].to_numpy(dtype="float64"), f[col].to_numpy(dtype="float64")
        if (np.isnan(a) != np.isnan(b)).any():
            out[col] = float("inf")
            continue
        here = ~np.isnan(a)
        out[col] = float(np.abs(a[here] - b[here]).max()) if here.any() else 0.0
    return out


def judge(model: str, diffs: dict) -> dict:
    """Pass / fail of one model's re-score: identical for XGBoost and the rules, within
    TOLERANCE for a network (minutes and next-leg minutes 0.001, chance 0.0001)."""
    minutes = max([v for c, v in diffs.items() if c not in PROBABILITY_COLUMNS] or [0.0])
    prob = max([v for c, v in diffs.items() if c in PROBABILITY_COLUMNS] or [0.0])
    exact = model in EXACT_MODELS
    passed = (minutes == 0 and prob == 0) if exact else (
        minutes <= TOLERANCE["minutes"] and prob <= TOLERANCE["prob"])
    return {"rule": "identical" if exact else "GPU rounding only", "max_diff_minutes": minutes,
            "max_diff_prob": prob, "columns": diffs, "passed": bool(passed)}


SCORE_KEYS = ("mae", "mae_late", "mae_storm", "roc_auc", "pr_auc", "ece", "precision", "recall",
              "f1", "cost_per_1000")
METRIC_TOLERANCE = 1e-9         # XGBoost and the rules: the saved validation scores, exactly


def metric_differences(saved: dict, fresh: dict) -> dict:
    """{score: |saved - fresh|} for the scores both give (missing or not finite: skipped)."""
    out = {}
    for k in SCORE_KEYS:
        a, b = saved.get(k), fresh.get(k)
        if a is not None and b is not None and np.isfinite(a) and np.isfinite(b):
            out[k] = abs(float(a) - float(b))
    return out


def compare_with_saved(cfg: dict, unit: dict, scored: Scored, costs: dict) -> list[dict]:
    """One record per model of the unit: its re-scored validation predictions vs the saved ones
    (judge), and the scores of frozen_scores (the test metrics, frozen thresholds) on them vs the
    model's saved validation scores: identical for XGBoost and the rules (the thresholds were
    chosen on these rows, so the alert scores must come back exactly); reported for networks."""
    folder = run_dir(cfg, unit["run"])
    out = []
    if unit["run"] == production.XGB_RUN:
        saved = pd.read_parquet(folder / "predictions.parquet")
        saved_next = pd.read_parquet(folder / "next_predictions.parquet")
        fresh, fresh_next = scored.files["predictions.parquet"], \
            scored.files["next_predictions.parquet"]
        for model, (cols, next_cols) in PHASE2_COLUMNS.items():
            diffs = max_differences(saved, fresh, cols)
            if next_cols:
                diffs |= max_differences(saved_next, fresh_next, next_cols)
            out.append({"run": unit["run"], "model": model, "rows": len(fresh),
                        **judge(model, diffs)})
    else:
        saved = pd.read_parquet(folder / "predictions.parquet")
        fresh = scored.files["predictions.parquet"]
        cols = [c for c in ("pred_delay", "pred_late15", "pred_next_delay")
                if c in saved.columns]
        model = unit["entries"][0]["model"]
        out.append({"run": unit["run"], "model": model, "rows": len(fresh),
                    **judge(model, max_differences(saved, fresh, cols))})
    entries = {e["model"]: e for e in unit["entries"]}
    for record in out:
        entry = entries[record["model"]]
        phase2 = unit["run"] == production.XGB_RUN
        fresh_scores = frozen_scores(scored.frames[record["model"]], thresholds_used(entry),
                                     costs, record["model"] not in ("naive_upstream",
                                                                    "naive_buffer"), cfg)
        diffs = metric_differences(
            production.scores_of(cfg, unit["run"], record["model"] if phase2 else None),
            fresh_scores)
        record["metrics_max_diff"] = max(diffs.values(), default=0.0)
        record["metrics_columns"] = diffs
        if record["model"] in EXACT_MODELS and record["metrics_max_diff"] > METRIC_TOLERANCE:
            record["passed"] = False
    return out


def rescore(cfg: dict, log=say) -> dict:
    """Step 2: every frozen model re-scored on validation through this path and compared with
    its saved validation predictions; stops at the first model that does not reproduce."""
    manifest = test_inputs.verify_freeze(cfg)
    path = results_dir(cfg) / RESCORE_FILE
    records, frames = [], {}
    report = {"created": None, "freeze_sha256": test_inputs.freeze_sha(cfg),
              "scoring_code_sha256": scoring_code_sha(), "tolerance": TOLERANCE,
              "exact_models": list(EXACT_MODELS), "models": records}
    with Timer() as total:
        win = validation_window(cfg)
        log(f"validation: {len(win.rows):,} flights; re-scoring "
            f"{len(manifest['models'])} frozen models")
        for unit in work_units(manifest):
            with Timer() as t:
                scored = score_unit(win, unit, frames)
            frames |= {(unit["run"], m): f for m, f in scored.frames.items()
                       if (unit["run"], m) in NEEDED_BY_AVERAGE}
            found = compare_with_saved(cfg, unit, scored, manifest["costs"])
            for r in found:
                r["seconds"] = round(t.seconds, 1)
                log(f"{r['run']} / {r['model']}: max diff {r['max_diff_minutes']:.2e} min, "
                    f"{r['max_diff_prob']:.2e} chance; scores {r['metrics_max_diff']:.1e} -> "
                    f"{'ok' if r['passed'] else 'FAILED'}")
            records += found
            if not all(r["passed"] for r in found):
                break
    networks = [r for r in records if r["model"] not in EXACT_MODELS]
    report.update(
        created=str(pd.Timestamp.now().floor("s")), seconds=total.seconds,
        models_rescored=len(records), expected=len(manifest["models"]),
        identical_models=sum(r["max_diff_minutes"] == 0 and r["max_diff_prob"] == 0
                             for r in records),
        network_max_diff_minutes=max([r["max_diff_minutes"] for r in networks] or [0.0]),
        network_max_diff_prob=max([r["max_diff_prob"] for r in networks] or [0.0]),
        passed=bool(len(records) == len(manifest["models"])
                    and all(r["passed"] for r in records)))
    test_inputs.write_json(path, report)
    if not report["passed"]:
        bad = [f"{r['run']}/{r['model']}" for r in records if not r["passed"]]
        raise RuntimeError(f"the scoring path does not reproduce the frozen validation "
                           f"predictions ({bad}): see {path}. The test months stay closed.")
    log(f"re-score passed: {report['identical_models']} of {len(records)} models identical; "
        f"networks within {report['network_max_diff_minutes']:.2e} min / "
        f"{report['network_max_diff_prob']:.2e} chance ({total.seconds:.0f} s) -> {path}")
    return report


# ---- step 3: the test months, once --------------------------------------------------------------

def thresholds_used(entry: dict) -> dict:
    """The thresholds frozen on validation, exactly as the freeze lists them (a cheapest-cost
    threshold saved as null = +inf = no alert)."""
    t = entry["thresholds"]
    cost = t["cheapest_cost"]
    return {"best_f1": float(t["best_f1"]),
            "cheapest_cost": float("inf") if cost is None else float(cost)}


def frozen_scores(frame: pd.DataFrame, thresholds: dict, costs: dict, is_probability: bool,
                  cfg: dict) -> dict:
    """Every score of one model on the test rows, the alerts at the FROZEN thresholds (nothing
    is chosen on these rows): precision / recall / F1 at the best-F1 threshold, the cost per
    1,000 flights at the cheapest-cost threshold, both chosen on validation."""
    y15, score = frame["y_dep_del15"], frame["pred_late15"].to_numpy(dtype="float64")
    out = {"rows": len(frame),
           **score_metrics(frame, "pred_delay", "pred_late15", is_probability, cfg, False)}
    out.update(metrics.at_threshold(y15, score, thresholds["best_f1"]))
    alert = score >= thresholds["cheapest_cost"]
    out.update(cost_threshold=thresholds["cheapest_cost"], cost_alert_share=float(alert.mean()),
               cost_per_1000=metrics.alert_cost(y15, alert, costs["cost_missed_delay"],
                                                costs["cost_false_alarm"]),
               thresholds_from="validation (frozen)")
    return out


def next_scores(frame: pd.DataFrame) -> dict | None:
    """Next-leg MAE (all labelled next legs and the late ones) and the ROC-AUC of its minutes;
    None for a model without a next-leg prediction."""
    part = frame[frame["next_label_ok"].astype(bool)] if "next_label_ok" in frame else frame[:0]
    if part.empty or part["pred_next_delay"].isna().all():
        return None
    y, y15, p = part["y_next_dep_delay"], part["y_next_dep_del15"], part["pred_next_delay"]
    return {"rows": len(part), "mae": metrics.mae(y, p), "mae_late": metrics.mae(y, p, y15.eq(1)),
            "roc_auc": metrics.roc_auc(y15, p)}


def model_report(frame: pd.DataFrame, entry: dict, costs: dict, cfg: dict) -> dict:
    is_probability = entry["model"] not in ("naive_upstream", "naive_buffer")
    thresholds = thresholds_used(entry)
    return {"model": frozen_scores(frame, thresholds, costs, is_probability, cfg),
            "thresholds": thresholds, "next_leg": next_scores(frame),
            "groups": group_metrics(frame, "pred_delay", "pred_late15"),
            "reliability": (metrics.reliability_table(frame["y_dep_del15"],
                                                      frame["pred_late15"])
                            if is_probability else None)}


def encoder_checks(cfg: dict, unit: dict, window: tuple[str, str]) -> dict:
    """No encoder of the run learned from (or was early-stopped on) a test flight."""
    out = {}
    for e in unit["entries"]:
        s = e["settings"]
        names = []
        if e["family"] == "phase3" and s.get("kind") in ("text", "radar"):
            names.append(embed.TEXT_ENCODER if s["kind"] == "text" else s["encoder"])
        if e["family"] == "phase4_fusion":
            names += [n for n, m in ((embed.TEXT_ENCODER, "text"),
                                     (fusion.RADAR_ENCODER, "radar")) if m in s["modalities"]]
        for name in names:
            out[name] = radar_cnn.check_encoder_window(
                radar_cnn.encoder_training_flights(cfg, name), name, window, False)
    return out


def test_dir(cfg: dict, run: str) -> Path:
    return run_dir(cfg, run) / TEST_SUBDIR


def is_finished(cfg: dict, run: str) -> bool:
    return (test_dir(cfg, run) / "metrics.json").exists()


def mlflow_name(run: str, model: str) -> str:
    return f"test_{run}" + (f"_{model}" if run == production.XGB_RUN else "")


def log_mlflow(cfg: dict, unit: dict, reports: dict, marker: dict, window) -> dict:
    """One MLflow run per model, tagged test. Returns {model: run id}."""
    mlflow = mlflow_setup(cfg, EXPERIMENT)
    ids = {}
    for e in unit["entries"]:
        r = reports[e["model"]]
        m, nxt = r["model"], r["next_leg"]
        with mlflow.start_run(run_name=mlflow_name(unit["run"], e["model"])) as run:
            mlflow.set_tags({"phase": "4", "part": "3", "split": "test", "test": "true",
                             "source_run": unit["run"], "model": e["model"],
                             "family": e["family"], "production": str(e["production"]).lower(),
                             "freeze_sha256": marker["freeze_sha256"][:16]})
            mlflow.log_params({"source_run": unit["run"], "model": e["model"],
                               "test_start": window[0], "test_end": window[1],
                               "rows": m["rows"],
                               "best_f1_threshold": r["thresholds"]["best_f1"],
                               "cost_threshold": r["thresholds"]["cheapest_cost"],
                               "thresholds_from": "validation (frozen)"})
            mlflow.log_metrics(_finite({**{k: m.get(k) for k in (
                "mae", "mae_late", "mae_storm", "roc_auc", "pr_auc", "ece", "precision",
                "recall", "f1", "cost_per_1000")},
                **({"next_mae": nxt["mae"]} if nxt else {})}))
            ids[e["model"]] = run.info.run_id
    return ids


def write_test_results(cfg: dict, unit: dict, scored: Scored, reports: dict, marker: dict,
                       window, log_fn=log_mlflow) -> Path:
    """<run>/test/ written once: predictions + metrics.json (+ MLflow run ids). Refuses if the
    folder exists (a finished model is never overwritten); written to test.part first and
    renamed at the end, so a crash leaves no half-finished result."""
    final = test_dir(cfg, unit["run"])
    if final.exists():
        raise FileExistsError(f"{final} exists: finished test results are never overwritten")
    work = final.with_name(TEST_SUBDIR + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    for name, table in scored.files.items():
        table.to_parquet(work / name, index=False)
    frozen = {e["model"]: e for e in unit["entries"]}
    body = {"run": {"name": unit["run"], "split": "test", "months": list(window),
                    "scored": str(pd.Timestamp.now().floor("s")),
                    "freeze_sha256": marker["freeze_sha256"],
                    "frozen_files": {k: v["sha256"] for e in unit["entries"]
                                     for k, v in e["files"].items()},
                    "production": any(e["production"] for e in unit["entries"])},
            "rows": {"evaluate": len(next(iter(scored.frames.values()))),
                     "evaluate_days": int(next(iter(scored.frames.values()))["id_date"]
                                          .nunique())},
            "checks": scored.checks}
    if unit["run"] == production.XGB_RUN:
        body["models"] = {m: reports[m]["model"] for m in frozen}
        for key in ("thresholds", "next_leg", "groups", "reliability"):
            body[key] = {m: reports[m][key] for m in frozen}
    else:
        (model,) = frozen
        body |= reports[model]
    body["mlflow_run_ids"] = log_fn(cfg, unit, reports, marker, window)
    (work / "metrics.json").write_text(json.dumps(to_json(body), indent=2), encoding="utf-8")
    work.rename(final)
    return final


def open_test(cfg: dict, info: dict) -> dict:
    """The one-time marker: created once (exclusive create), before the first test row is
    read. Later runs reuse it, and stop if the freeze changed since."""
    path = results_dir(cfg) / MARKER_FILE
    if path.exists():
        marker = read_json(path)
        if marker["freeze_sha256"] != info["freeze_sha256"]:
            raise RuntimeError("the freeze changed after the test months were opened: stop")
        return marker
    with open(path, "x", encoding="utf-8") as fh:
        fh.write(json.dumps(to_json(info), indent=2))
    return info


def check_ready(cfg: dict, manifest: dict) -> tuple[dict, dict]:
    """(re-score report, test inputs log), after checking both match the current freeze and the
    re-score was made with the current scoring code."""
    sha = test_inputs.freeze_sha(cfg)
    path = results_dir(cfg) / RESCORE_FILE
    if not path.exists():
        raise FileNotFoundError("no validation re-score: run python -m src.models.test_scoring "
                                "rescore first")
    rescored = read_json(path)
    if not rescored.get("passed"):
        raise RuntimeError("the validation re-score did not pass: the test months stay closed")
    if rescored["freeze_sha256"] != sha:
        raise RuntimeError("the re-score was made with another freeze: run rescore again")
    changed = [f for f, h in scoring_code_sha().items()
               if rescored["scoring_code_sha256"].get(f) != h]
    if changed:
        raise RuntimeError(f"the scoring code changed since the re-score ({changed}): run "
                           "rescore again")
    inputs_log = test_inputs.read_log(cfg)
    if not inputs_log.get("complete") or inputs_log["freeze_sha256"] != sha \
            or inputs_log["months"] != test_inputs.test_months(cfg):
        raise RuntimeError("the test inputs are incomplete or were built with another freeze")
    return rescored, inputs_log


def window_facts(win: Window, manifest: dict) -> dict:
    """Rows, days, unseen category levels (-> missing for XGBoost, the unseen code 0 for the
    networks) and unseen rotation airports (code 0) of the test flights."""
    levels = read_json(run_dir(win.cfg, production.XGB_RUN) / "inputs.json")["categories"]
    unseen = data.unseen_levels(win.rows, levels)
    flights = {c: int(win.rows[c].astype(object).isin(v).sum()) for c, v in unseen.items()}
    facts = {"rows": len(win.rows), "days": int(win.rows["id_date"].nunique()),
             "late_share": float(win.rows["y_dep_del15"].mean()),
             "next_label_ok": int(win.rows["next_label_ok"].sum()),
             "unseen_levels": unseen, "flights_with_unseen_level": flights}
    if win._seq:                     # every SequencePrep has the same airports (training legs)
        _, codes, lengths = next(iter(win._seq.values()))
        here = np.arange(codes.shape[1])[None, :] < lengths[:, None]
        facts["rotation_legs"] = int(here.sum())
        facts["rotation_unseen_airport_legs"] = int(((codes[..., 1:] == 0).any(-1) & here).sum())
    return facts


def score_test(cfg: dict, log=say) -> dict:
    """Step 3: the test months, once. Every frozen model still without test results is scored
    with its frozen thresholds; the average last."""
    manifest = test_inputs.verify_freeze(cfg)
    rescored, inputs_log = check_ready(cfg, manifest)
    if manifest["costs"] != {"cost_missed_delay": cfg["cost_missed_delay"],
                             "cost_false_alarm": cfg["cost_false_alarm"]}:
        raise ValueError("config.yaml costs differ from the frozen costs")
    todo = [u for u in work_units(manifest) if not is_finished(cfg, u["run"])]
    if not todo:
        log("every frozen model already has its test results: nothing to do")
        return read_json(results_dir(cfg) / MARKER_FILE)
    months = test_inputs.test_months(cfg)
    marker = open_test(cfg, {
        "opened": str(pd.Timestamp.now().floor("s")),
        "freeze_file": str(results_dir(cfg) / production.FREEZE_FILE),
        "freeze_sha256": test_inputs.freeze_sha(cfg), "freeze_created": manifest["created"],
        "test_months": months, "models": len(manifest["models"]),
        "production": manifest["production"]["run"],
        "validation_rescore": {k: rescored[k] for k in (
            "created", "models_rescored", "identical_models", "network_max_diff_minutes",
            "network_max_diff_prob", "passed")},
        "test_inputs": {"created": inputs_log["created"],
                        "parity_min_cosine": inputs_log["parity"]["min_cosine"]},
        "scoring_code_sha256": rescored["scoring_code_sha256"],
        "code_changed_since_freeze": code_changed_since_freeze(manifest),
        "note": "written once, before the first test row was read; nothing is chosen on the "
                "test months"})
    log(f"test months opened (marker {marker['opened']}); {len(todo)} runs to score")
    with Timer() as total:
        win = test_window(cfg)
        log(f"test: {len(win.rows):,} flights, {win.rows['id_date'].nunique()} days")
        frames = {}
        for unit in todo:
            if unit["entries"][0]["model"] == "average":
                for run, model in NEEDED_BY_AVERAGE - set(frames):
                    frames[(run, model)] = production.model_frame(cfg, model if run ==
                                                                  production.XGB_RUN else run,
                                                                  subdir=TEST_SUBDIR)
            with Timer() as t:
                scored = score_unit(win, unit, frames)
            frames |= {(unit["run"], m): f for m, f in scored.frames.items()
                       if (unit["run"], m) in NEEDED_BY_AVERAGE}
            scored.checks["encoders"] = encoder_checks(cfg, unit, win.months)
            reports = {e["model"]: model_report(scored.frames[e["model"]], e,
                                                manifest["costs"], cfg)
                       for e in unit["entries"]}
            write_test_results(cfg, unit, scored, reports, marker, win.months)
            first = reports[unit["entries"][-1]["model"]]["model"]
            log(f"{unit['run']}: test MAE {first['mae']:.3f}, ROC-AUC {first['roc_auc']:.4f} "
                f"({t.seconds:.0f} s)")
        facts = window_facts(win, manifest)
    facts.update(seconds=total.seconds, finished=str(pd.Timestamp.now().floor("s")))
    test_inputs.write_json(results_dir(cfg) / WINDOW_FILE, facts)
    missing = [u["run"] for u in work_units(manifest) if not is_finished(cfg, u["run"])]
    if missing:
        raise RuntimeError(f"{len(missing)} runs have no test results: {missing[:3]}")
    test_inputs.verify_freeze(cfg)
    log(f"test scoring done in {total.seconds:.0f} s: every frozen model has its test results")
    return marker


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Score every frozen model: validation re-score, "
                                            "then the test months once (Phase 4 part 3).")
    p.add_argument("action", choices=("rescore", "score"))
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.action == "rescore":
        rescore(cfg)
    else:
        score_test(cfg)


if __name__ == "__main__":
    main()
