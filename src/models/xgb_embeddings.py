"""Phase 4 part 2: XGBoost with the text and radar embeddings added as compressed inputs
(a production-model challenger of the fusion rule; validation only).

- One PCA per embedding table: METAR and TAF (decoded sentences, frozen MiniLM, 384 numbers)
  and radar (frozen ResNet18, 512 numbers). Each is fitted on the distinct units used by
  TRAINING flights only (a validation unit never moves the mean or the directions), with 16
  components (fixed in advance, not tuned). Exact PCA: mean and covariance summed in chunks,
  then the eigenvectors of the covariance; each direction's sign is fixed (largest entry
  positive) so the same data always gives the same inputs.
- Applied to each slot: 4 text slots (origin / destination METAR and TAF) + 2 radar slots
  (origin / destination) x 16 = 96 extra inputs x_pca_<slot>_<k> next to the 82 Phase 2 inputs.
  A missing slot (no unit: masked in the fusion) gets NaN components, which XGBoost handles
  natively.
- Same settings as main_2024_2025 (minutes B10, chance C8, next leg B10: parameters read from
  its settings.json), early stopping on validation. Every training row is kept; the training
  matrix is given to XGBoost in chunks (boosting.FrameChunks), float32, to keep the memory low.

Usage (repo root, inside the venv):
    python -m src.models.xgb_embeddings
Writes <results_dir>/p4_xgb_embeddings/ (metrics.json, predictions.parquet, settings.json,
inputs.json, pca.npz, models/*.ubj) and one MLflow run in phase4_fusion. Refuses to start until
the fusion rule is written in docs/learning_log.md; the test months stay locked.
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch

from src.ingest.utils import load_config
from src.models import boosting, data, fusion, metrics, report, rules, units
from src.models.tracking import PeakMemory, mlflow_setup, process_peak_gb, run_dir
from src.models.train_baselines import (
    KEYS,
    _finite,
    _mlflow_params,
    check_windows,
    group_metrics,
    read_settings,
    say,
    score_metrics,
    to_json,
)
from src.transform.silver_io import Timer

RUN = "p4_xgb_embeddings"
SETTINGS_FROM = report.MAIN_RUN
N_COMPONENTS = 16                      # fixed in advance (fusion rule), not tuned
SLOTS = (*fusion.TEXT_SLOTS, *fusion.RADAR_SLOTS)          # (slot, embedding table)
TABLES = ("metar", "taf", "radar")
CHUNK_ROWS = 500_000
TASK_COLUMNS = {"delay": "pred_delay", "late15": "pred_late15", "next_delay": "pred_next_delay"}


def pca_names(slot: str, k: int = N_COMPONENTS) -> list[str]:
    return [f"x_pca_{slot}_{j:02d}" for j in range(1, k + 1)]


PCA_FEATURES = [name for slot, _ in SLOTS for name in pca_names(slot)]


# ---- PCA ----------------------------------------------------------------------------------------

class Pca:
    """Exact PCA of the rows of a matrix (float16 / float32), fitted from chunk sums."""

    def __init__(self, mean: np.ndarray, components: np.ndarray, explained: np.ndarray,
                 n_fit: int):
        self.mean, self.components = mean, components          # (d,), (k, d)
        self.explained, self.n_fit = explained, n_fit          # share of the variance, rows

    @classmethod
    def fit(cls, matrix, rows: np.ndarray, k: int = N_COMPONENTS,
            chunk: int = 200_000) -> Pca:
        """Fit on matrix[rows] (rows may repeat: one per unit, several units can share a
        cached text)."""
        rows = np.asarray(rows, dtype=np.int64)
        if len(rows) <= k:
            raise ValueError(f"{len(rows)} rows are too few for {k} components")
        d = matrix.shape[1]
        s1, s2 = np.zeros(d), np.zeros((d, d))
        for start in range(0, len(rows), chunk):
            x = np.asarray(matrix[rows[start:start + chunk]], dtype=np.float64)
            s1 += x.sum(axis=0)
            s2 += x.T @ x
        n = len(rows)
        mean = s1 / n
        cov = (s2 - n * np.outer(mean, mean)) / (n - 1)
        values, vectors = np.linalg.eigh(cov)                  # ascending eigenvalues
        order = np.argsort(values)[::-1][:k]
        comps = vectors[:, order].T                            # (k, d)
        flip = np.sign(comps[np.arange(k), np.abs(comps).argmax(axis=1)])
        comps = comps * flip[:, None]                          # largest entry positive
        explained = values[order] / values.clip(min=0).sum()
        return cls(mean, comps, explained, n)

    def transform(self, x, chunk: int = 200_000) -> np.ndarray:
        """(n, k) float32 components of the rows of x."""
        out = np.empty((len(x), len(self.components)), dtype=np.float32)
        for start in range(0, len(x), chunk):
            part = np.asarray(x[start:start + chunk], dtype=np.float64)
            out[start:start + chunk] = (part - self.mean) @ self.components.T
        return out

    def to_dict(self) -> dict:
        return {"n_fit": self.n_fit, "explained": self.explained.tolist(),
                "explained_total": float(self.explained.sum())}


def distinct_training_units(flight_units: pa.Table, train_keys, slots) -> pa.Array:
    """The distinct unit keys of `slots` used by the TRAINING flights `train_keys` (from a
    table with id_flight_key and the slot columns; NULL = no unit)."""
    position = fusion.flight_positions(flight_units["id_flight_key"], train_keys)
    parts = [fusion._chunked(flight_units[slot]).take(position).combine_chunks()
             .cast(pa.large_string()) for slot in slots]
    return pc.unique(pa.concat_arrays(parts).drop_null())


def slot_components(slot_rows: np.ndarray, table_components: np.ndarray) -> np.ndarray:
    """(n, k) components of each flight's unit of one slot: the components of its table row,
    NaN when the flight has no unit (row -1)."""
    out = np.full((len(slot_rows), table_components.shape[1]), np.nan, dtype=np.float32)
    here = slot_rows >= 0
    out[here] = table_components[slot_rows[here]]
    return out


def compressed_inputs(cfg: dict, train_keys: np.ndarray, eval_keys: np.ndarray,
                      log=say) -> tuple[np.ndarray, np.ndarray, dict, dict]:
    """(training block (n_train, 96), evaluation block (n_eval, 96), {table: Pca},
    {table: count}). One table at a time on the CPU, freed before the next one."""
    path = units.units_dir(cfg) / "flight_units.parquet"
    cpu = torch.device("cpu")
    blocks = [np.full((len(keys), len(PCA_FEATURES)), np.nan, dtype=np.float32)
              for keys in (train_keys, eval_keys)]
    fitted, counts = {}, {}
    for table in TABLES:
        slots = [(s, t, "") for s, t in SLOTS if t == table]
        unit_keys, rows_of_unit, tensor = fusion.table_to_device(cfg, table, cpu)
        matrix = tensor.numpy()
        maps = {table: (unit_keys, rows_of_unit)}
        flights = pq.read_table(path, columns=["id_flight_key", *[s for s, _, _ in slots]])
        distinct = distinct_training_units(flights, train_keys, [s for s, _, _ in slots])
        fit_rows = fusion.unit_rows(distinct, unit_keys, rows_of_unit, table)
        del flights
        pca = Pca.fit(matrix, fit_rows)
        comps = pca.transform(matrix)
        indexes = fusion.flight_slot_rows(cfg, [train_keys, eval_keys], slots, maps)
        for block, index in zip(blocks, indexes, strict=True):
            for j, (slot, _, _) in enumerate(slots):
                start = PCA_FEATURES.index(pca_names(slot)[0])
                block[:, start:start + N_COMPONENTS] = slot_components(index[:, j], comps)
        fitted[table], counts[table] = pca, {"table_rows": int(len(matrix)),
                                             "training_units": int(len(fit_rows))}
        log(f"PCA {table}: {len(fit_rows):,} distinct training units of {len(matrix):,} table "
            f"rows, {N_COMPONENTS} components keep {pca.explained.sum():.1%} of the variance")
        del unit_keys, rows_of_unit, tensor, matrix, comps, indexes
        fusion.release_memory()
    return blocks[0], blocks[1], fitted, counts


# ---- the run ------------------------------------------------------------------------------------

def read_window(cfg: dict, window: tuple[str, str]) -> pd.DataFrame:
    """label_ok rows of a window, month by month (low memory): inputs, labels, identifiers."""
    return fusion.read_rows(cfg, window, with_features=True)


def total_gain_shares(model, features: list[str]) -> dict:
    """Share of the model's total split gain on the 82 Phase 2 inputs and on the compressed
    METAR / TAF / radar inputs (a rough indicator only: gain is not accuracy)."""
    gain = model.get_score(importance_type="total_gain")
    total = sum(gain.values()) or 1.0
    groups = {"phase2": 0.0, "metar": 0.0, "taf": 0.0, "radar": 0.0}
    for name, value in gain.items():
        if name.startswith("x_pca_"):
            groups[name.split("_")[3]] += value                 # x_pca_o_metar_01 -> metar
        else:
            groups["phase2"] += value
    return {g: v / total for g, v in groups.items()} | {"inputs_used": len(gain),
                                                        "inputs": len(features)}


def train_xgb_embeddings(cfg: dict, *, run_name: str = RUN, force: bool = False,
                         experiment: str = fusion.EXPERIMENT, rule_path=None) -> dict:
    """Train the three XGBoost models with the compressed embeddings, early-stopped and scored
    on validation; save them under <results_dir>/<run_name>/ and log one MLflow run."""
    rule = report.decision_rule(rule_path or report.LEARNING_LOG,
                                topic=report.FUSION_RULE_TOPIC)
    train, evaluate = fusion.default_windows(cfg)
    if not check_windows(cfg, train, evaluate):          # time split + test lock first
        raise ValueError("XGBoost + embeddings is early-stopped on the validation split only")
    final_dir = run_dir(cfg, run_name)
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} exists: pass --force")
    reused = read_settings(cfg, SETTINGS_FROM)
    chosen = {t: {k: s[k] for k in ("name", "x_dest", "max_depth", "params")}
              for t, s in reused["chosen"].items()}
    main_inputs = json.loads((run_dir(cfg, SETTINGS_FROM) / "inputs.json").read_text(
        encoding="utf-8"))
    gold = data.gold_version(cfg)
    work = final_dir.with_name(run_name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    (work / "models").mkdir(parents=True)
    mlflow = mlflow_setup(cfg, experiment)
    full_runs = {}
    with Timer() as total, PeakMemory() as memory:
        say(f"run {run_name}: XGBoost + {len(PCA_FEATURES)} compressed embedding inputs, "
            f"settings of {SETTINGS_FROM}; train {train[0]} -> {train[1]}, evaluate "
            f"{evaluate[0]} -> {evaluate[1]} | Gold {gold['gold_sha256']}")
        with Timer() as t_rows:
            train_rows = read_window(cfg, train)
            levels = data.fit_categories(train_rows)
            train_rows = data.apply_categories(train_rows, levels)
            eval_rows = data.apply_categories(read_window(cfg, evaluate), levels)
            fusion.release_memory()
        features, constant = data.model_features(train_rows)
        if features != main_inputs["features"]:
            raise ValueError(f"the inputs differ from {SETTINGS_FROM}: same 82 inputs required")
        say(f"rows: train {len(train_rows):,}, evaluation {len(eval_rows):,} in "
            f"{t_rows.seconds:.0f} s | {len(features)} inputs + {len(PCA_FEATURES)} compressed")
        train_keys = train_rows["id_flight_key"].to_numpy(dtype=object)
        eval_keys = eval_rows["id_flight_key"].to_numpy(dtype=object)
        with Timer() as t_pca:
            pca_train, pca_eval, fitted, counts = compressed_inputs(cfg, train_keys, eval_keys)
        present = {slot: float(np.isfinite(pca_train[:, PCA_FEATURES.index(pca_names(slot)[0])])
                               .mean()) for slot, _ in SLOTS}
        preds = eval_rows[KEYS + fusion.LABEL_COLS + fusion.NEXT_COLS].copy()
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            mlflow.set_tags({"phase": "4", "kind": "production_challenger",
                             "model": "xgboost_embeddings"})
            mlflow.log_params(_mlflow_params({
                "settings_from": SETTINGS_FROM, "n_components": N_COMPONENTS,
                "tables": "+".join(TABLES), "text_form": fusion.TEXT_FORM,
                "radar_encoder": fusion.RADAR_ENCODER, "train_start": train[0],
                "train_end": train[1], "eval_start": evaluate[0], "eval_end": evaluate[1],
                "train_rows": len(train_rows), "eval_rows": len(eval_rows),
                "n_features": len(features) + len(PCA_FEATURES), "chunk_rows": CHUNK_ROWS,
                **gold}))
            mlflow.log_text(rule, "fusion_rule.md")
            models = {}
            for task_name, column in TASK_COLUMNS.items():
                task = boosting.TASKS[task_name]
                setting = chosen[task_name]
                cols = boosting.setting_features(features, setting)
                data.check_inputs([*cols, *PCA_FEATURES])
                train_index = (np.arange(len(train_rows)) if task.rows == "label_ok" else
                               np.flatnonzero(train_rows[task.rows].to_numpy(dtype=bool)))
                eval_index = (np.arange(len(eval_rows)) if task.rows == "label_ok" else
                              np.flatnonzero(eval_rows[task.rows].to_numpy(dtype=bool)))
                chunks = boosting.FrameChunks(train_rows, cols, pca_train, PCA_FEATURES,
                                              task.label, train_index, CHUNK_ROWS)
                with Timer() as timer, PeakMemory() as task_memory:
                    model = boosting.fit_chunks(
                        chunks, task, boosting.setting_params(setting),
                        boosting.inputs_frame(eval_rows, cols, pca_eval, PCA_FEATURES,
                                              eval_index),
                        eval_rows[task.label].to_numpy(dtype="float32")[eval_index])
                all_rows = boosting.inputs_frame(eval_rows, cols, pca_eval, PCA_FEATURES,
                                                 np.arange(len(eval_rows)))
                preds[column] = boosting.predict(model, all_rows)     # every validation row
                score_rows = preds.iloc[eval_index]
                score = (metrics.roc_auc(score_rows[task.label], score_rows[column])
                         if task.metric == "auc"
                         else metrics.mae(score_rows[task.label], score_rows[column]))
                full_runs[task_name] = {
                    "setting": setting["name"], "x_dest": setting["x_dest"],
                    "n_trees": boosting.n_trees(model), "train_rows": len(train_index),
                    "n_features": len(cols) + len(PCA_FEATURES), "score_metric": task.metric,
                    "score": score, "train_seconds": timer.seconds,
                    "peak_memory_gb": task_memory.gb,
                    "gain_shares": total_gain_shares(model, [*cols, *PCA_FEATURES])}
                models[task_name] = model
                say(f"{task_name}: {task.metric} {score:.4f}, {boosting.n_trees(model)} trees, "
                    f"{timer.seconds:.0f} s, peak {task_memory.gb} GB")
                del chunks, all_rows
                fusion.release_memory()
            next_median = rules.constant_delay(
                train_rows.loc[train_rows["next_label_ok"], "y_next_dep_delay"])
            results = {
                "model": score_metrics(preds, "pred_delay", "pred_late15", True, cfg, True),
                "groups": group_metrics(preds, "pred_delay", "pred_late15"),
                "reliability": metrics.reliability_table(preds["y_dep_del15"],
                                                         preds["pred_late15"]),
                "next_leg": fusion.next_leg_scores(preds, next_median)}
            m, nl = results["model"], results["next_leg"]
            mlflow.log_metrics(_finite({**{k: m.get(k) for k in (
                "mae", "mae_late", "mae_storm", "roc_auc", "pr_auc", "ece", "f1",
                "cost_per_1000")}, "next_mae": nl["mae"],
                **{f"n_trees_{t}": v["n_trees"] for t, v in full_runs.items()}}))
            settings = {"source_run": SETTINGS_FROM, "n_components": N_COMPONENTS,
                        "chunk_rows": CHUNK_ROWS, "base_params": boosting.BASE_PARAMS,
                        "chosen": {t: {**chosen[t], "n_trees": full_runs[t]["n_trees"]}
                                   for t in chosen},
                        "pca": {t: {**p.to_dict(), **counts[t]} for t, p in fitted.items()},
                        "constants": {"next_median_delay_min": next_median}}
            inputs = {"features": features, "dropped_constant": constant,
                      "compressed": PCA_FEATURES, "slots": [s for s, _ in SLOTS],
                      "slot_table": dict(SLOTS),
                      "features_per_model": {t: [*boosting.setting_features(features,
                                                                            chosen[t]),
                                                 *PCA_FEATURES] for t in chosen},
                      "categories": levels, "text_form": fusion.TEXT_FORM,
                      "radar_encoder": fusion.RADAR_ENCODER,
                      "present_share_train": present,
                      "nan_means": "no unit for that slot (masked in the fusion)"}
            report_json = {
                "run": {"name": run_name, "experiment": experiment, "mlflow_run_id": run_id,
                        "train": list(train), "evaluate": list(evaluate),
                        "on_validation": True, "settings_from": SETTINGS_FROM,
                        "created": str(pd.Timestamp.now().floor("s"))},
                "gold": gold,
                "rows": {"train": len(train_rows), "evaluate": len(eval_rows),
                         "evaluate_days": int(preds["id_date"].nunique())},
                **results, "full_runs": full_runs,
                "timing": {"rows_seconds": t_rows.seconds, "pca_seconds": t_pca.seconds}}
            preds.to_parquet(work / "predictions.parquet", index=False)
            for name, model in models.items():
                model.save_model(work / "models" / f"{name}.ubj")
            np.savez(work / "pca.npz", **{f"{t}_{part}": getattr(p, part) for t, p in
                                          fitted.items() for part in ("mean", "components")})
            for file, content in (("settings.json", settings), ("inputs.json", inputs)):
                (work / file).write_text(json.dumps(to_json(content), indent=2),
                                         encoding="utf-8")
            mlflow.log_artifact(str(work / "settings.json"))
    report_json["timing"]["total_seconds"] = total.seconds
    report_json["memory"] = {"peak_gb": memory.gb, "process_peak_gb": process_peak_gb()}
    (work / "metrics.json").write_text(json.dumps(to_json(report_json), indent=2),
                                       encoding="utf-8")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    work.rename(final_dir)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"total_seconds": total.seconds, "peak_memory_gb": memory.gb})
        mlflow.log_artifact(str(final_dir / "metrics.json"))
        mlflow.set_tag("results_dir", str(final_dir))
    m = report_json["model"]
    say(f"run {run_name} done in {total.seconds:.0f} s, peak {memory.gb} GB: MAE "
        f"{m['mae']:.3f} min, ROC-AUC {m['roc_auc']:.4f}, next-leg MAE "
        f"{report_json['next_leg']['mae']:.3f} -> {final_dir}")
    return report_json


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="XGBoost + compressed text and radar embeddings "
                                            "(Phase 4 production challenger, validation).")
    p.add_argument("--run-name", default=RUN)
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    train_xgb_embeddings(load_config(), run_name=args.run_name, force=args.force)


if __name__ == "__main__":
    main()
