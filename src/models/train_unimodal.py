"""Phase 3 unimodal models: train, evaluate, log to MLflow, save the results (steps 3.1-3.4).

Usage (from the repo root, inside the venv):
    python -m src.models.train_unimodal --kind tabular --run-name p3_tabular_mlp
    python -m src.models.train_unimodal --kind text --representation raw --run-name p3_text_raw
    python -m src.models.train_unimodal --kind text --representation decoded \
        --run-name p3_text_decoded
    python -m src.models.train_unimodal --kind text --representation raw_stripped \
        --run-name p3_text_raw_stripped     (raw text without station id and times)
    python -m src.models.train_unimodal --kind weather_numbers --run-name p3_weather_numbers
    python -m src.models.train_unimodal --kind radar --encoder resnet18 --run-name p3_radar_resnet18
    python -m src.models.train_unimodal --kind radar --encoder small_cnn \
        --run-name p3_radar_small_cnn
    python -m src.models.train_unimodal --kind radar_numbers --run-name p3_radar_numbers
    python -m src.models.train_unimodal --kind rotation --run-name p3_rotation_gru
    python -m src.models.train_unimodal --kind rotation_numbers --run-name p3_rotation_numbers
        (validation only: rotation is not weather, no summer window)
  summer window: add
        --train-end 2025-05 --eval-start 2025-06 --eval-end 2025-08 --settings-from <main run>
        and a run name ending in _summer; the small-CNN summer run uses --encoder
        small_cnn_summer (its twin trained without the summer months). The encoder rule decides
        the weather encoders on the summer window, with validation as a no-harm check
        (docs/project_plan.md §23); the number of epochs is still the one chosen on validation.

Kinds (one network shape for all, src/models/neural.py; they differ only by their inputs):
- tabular: the Phase 2 inputs (data.FEATURES minus the constant ones), with the explicit NaN
  encoding of src/models/tabular.py; saves a per-flight embedding for Phase 4;
- text: the frozen MiniLM embeddings of [origin METAR, origin TAF, destination METAR,
  destination TAF] + present flags, nothing else;
- weather_numbers: the parsed METAR / TAF numbers already in x_ (reference for text);
- radar: the frozen embeddings of the origin and destination radar units + present flags,
  nothing else;
- radar_numbers: the radar numbers already in x_ (reference for radar);
- rotation: the aircraft's earlier legs in its current chain (src/models/rotation.py, at most
  8, oldest first) through a small GRU (neural.RotationEncoder) whose final state is one masked
  slot; saves a per-flight embedding for Phase 4;
- rotation_numbers: Gold's x_has_prev, x_buffer_min, x_prev_* and x_chain_* (reference).
Every kind except tabular stops (RuleMissing) until the encoder selection rule is written in
docs/learning_log.md. A run also stops (EncoderLeak) if its encoder learned from a flight of its
evaluation window (radar_cnn.check_encoder_window); the frozen pretrained encoders learned from
no flight.

Early stopping on the validation split; with --settings-from (an evaluation window that is not
validation: the summer backtest) the best number of epochs of that run is reused and nothing is
chosen on that window. Writes <results_dir>/<run_name>/ (metrics.json, predictions.parquet,
settings.json, inputs.json, model.pt, + embeddings_<split>.parquet for tabular and rotation)
and one MLflow run. The test split is never read; nothing is written inside the repo.
"""
from __future__ import annotations

import argparse
import json
import shutil

import numpy as np
import pandas as pd
import torch

from src.ingest.utils import load_config
from src.models import data, embed, metrics, neural, radar_cnn, report, rotation, rules, units
from src.models.tabular import TabularPrep
from src.models.tracking import PeakMemory, mlflow_setup, process_peak_gb, run_dir
from src.models.train_baselines import (
    KEYS,
    _finite,
    _mlflow_params,
    check_windows,
    group_metrics,
    say,
    score_metrics,
    to_json,
)
from src.transform.silver_io import Timer, months_between

KINDS = ("tabular", "weather_numbers", "radar_numbers", "text", "radar", "rotation",
         "rotation_numbers")
NEEDS_RULE = ("weather_numbers", "radar_numbers", "text", "radar")   # parts of the comparisons
NUMBER_KINDS = ("tabular", "weather_numbers", "radar_numbers", "rotation_numbers")
ROTATION_PREFIXES = ("x_has_prev", "x_buffer_min", "x_prev_", "x_chain_")
EMBEDDING_KINDS = ("tabular", "rotation")      # per-flight embeddings saved for Phase 4
GRU_HIDDEN = 64
TEXT_SLOTS = (("o_metar", "metar"), ("o_taf", "taf"), ("d_metar", "metar"), ("d_taf", "taf"))
RADAR_SLOTS = (("o_radar", "radar"), ("d_radar", "radar"))
LABEL_COLS = ["y_dep_delay", "y_dep_del15"]
DEFAULTS = {"hidden": [512, 256], "dropout": 0.1, "lr": 1e-3, "batch_size": 4096,
            "weight_decay": 1e-4, "max_epochs": neural.MAX_EPOCHS, "patience": neural.PATIENCE}
# encoders used only by the summer runs -> the encoder of the validation run they copy
SUMMER_ONLY = {"small_cnn_summer": "small_cnn"}


def same_model(reused: dict, kind: str, representation: str | None,
               encoder: str | None) -> bool:
    """True if a run's saved settings (--settings-from) are the same model: same kind and text
    form, and the same encoder or its summer twin."""
    return (reused["kind"], reused.get("representation"), reused.get("encoder")) == (
        kind, representation, SUMMER_ONLY.get(encoder, encoder))


def encoder_check(cfg: dict, kind: str, encoder: str | None, evaluate: tuple[str, str],
                  on_validation: bool) -> dict | None:
    """The encoder of a text / radar run never learned from a flight of the evaluation window
    (raises radar_cnn.EncoderLeak otherwise); the summer-only encoders are refused on
    validation. Returns what was checked (saved in metrics.json)."""
    if kind not in ("text", "radar"):
        return None
    name = embed.TEXT_ENCODER if kind == "text" else encoder
    if on_validation and name in SUMMER_ONLY:
        raise ValueError(f"{name} is the encoder of the summer runs only: use "
                         f"{SUMMER_ONLY[name]} on validation")
    seen = radar_cnn.encoder_training_flights(cfg, name)
    return radar_cnn.check_encoder_window(seen, name, evaluate, on_validation)


def number_columns(kind: str, features: list[str]) -> list[str]:
    """The x_ inputs of a numbers model (none for the slot models)."""
    if kind == "tabular":
        return list(features)
    if kind == "weather_numbers":
        return [c for c in features if c.startswith(("x_o_metar", "x_o_taf", "x_d_metar",
                                                     "x_d_taf"))]
    if kind == "radar_numbers":
        return [c for c in features if c.startswith(("x_o_radar", "x_d_radar"))]
    if kind == "rotation_numbers":
        return [c for c in features if c.startswith(ROTATION_PREFIXES)]
    return []


def sequence_inputs(cfg: dict, train: tuple[str, str], evaluate: tuple[str, str],
                    train_rows: pd.DataFrame, eval_rows: pd.DataFrame):
    """(SequencePrep fitted on the TRAINING flights' legs, (numbers, codes, lengths) of the
    training rows, same of the evaluation rows) for the rotation GRU."""
    columns = ["id_flight_key", "seq_pos", "leg_status", "origin", "dest",
               *rotation.LEG_NUMBERS]
    train_legs = rotation.read_legs(cfg, months_between(*train), columns)
    train_legs = train_legs[train_legs["id_flight_key"].isin(train_rows["id_flight_key"])]
    prep = rotation.SequencePrep.fit(train_legs)
    seq_train = prep.arrays(train_rows["id_flight_key"], train_legs)
    del train_legs
    eval_legs = rotation.read_legs(cfg, months_between(*evaluate), columns)
    seq_eval = prep.arrays(eval_rows["id_flight_key"], eval_legs)
    return prep, seq_train, seq_eval


def slot_tables(cfg: dict, kind: str, representation: str | None, encoder: str | None):
    """(slot spec, {table: (unit_key -> row, matrix)}) of a slot model."""
    if kind == "text":
        tables = {u: embed.text_table(cfg, u, representation) for u in ("metar", "taf")}
        return TEXT_SLOTS, tables
    if kind == "radar":
        return RADAR_SLOTS, {"radar": embed.radar_table(cfg, encoder)}
    return (), {}


def slot_index(rows: pd.DataFrame, flight_units: pd.DataFrame, spec, row_maps) -> np.ndarray:
    """(n, n_slots) row of each flight's unit in its table, -1 = masked (no unit)."""
    found = rows[["id_flight_key"]].merge(flight_units, on="id_flight_key", how="left",
                                          validate="one_to_one")
    if found["id_split"].isna().any():
        raise ValueError(f"{int(found['id_split'].isna().sum())} flights are not in "
                         "flight_units.parquet: run python -m src.models.units again")
    out = np.empty((len(rows), len(spec)), dtype=np.int64)
    for j, (slot, table) in enumerate(spec):
        mapped = found[slot].map(row_maps[table])
        unknown = found[slot].notna() & mapped.isna()
        if unknown.any():
            raise ValueError(f"{int(unknown.sum())} {slot} units have no cached embedding")
        out[:, j] = mapped.fillna(-1).to_numpy(dtype=np.int64)
    return out


def read_rows(cfg: dict, window: tuple[str, str], with_features: bool) -> pd.DataFrame:
    """label_ok rows of a window: all inputs (numbers models) or only labels + identifiers."""
    if with_features:
        return data.load_rows(cfg, *window)
    columns = [*data.LABELS, *data.LABEL_FILTERS, *data.META]
    return data.read_label_ok(cfg, *window, columns)


def build_arrays(rows, prep, spec, flight_units, row_maps, sequence=None) -> neural.Arrays:
    seq_numbers, seq_codes, seq_len = sequence if sequence is not None else (None, None, None)
    return neural.Arrays(
        y_delay=rows["y_dep_delay"].to_numpy(np.float32),
        y_late=rows["y_dep_del15"].to_numpy(np.float32),
        numbers=prep.numbers(rows) if prep and prep.numeric else None,
        codes=prep.codes(rows) if prep and prep.categorical else None,
        slot_index=slot_index(rows, flight_units, spec, row_maps) if spec else None,
        slot_table=[t for _, t in spec],
        seq_numbers=seq_numbers, seq_codes=seq_codes, seq_len=seq_len)


def save_flight_embeddings(path, keys, emb: np.ndarray) -> None:
    embed.write_embeddings(path, keys, emb, "id_flight_key")


def train_unimodal(cfg: dict, *, experiment: str, run_name: str, kind: str,
                   train: tuple[str, str], evaluate: tuple[str, str],
                   representation: str | None = None, encoder: str | None = None,
                   settings_from: str | None = None, force: bool = False,
                   params: dict | None = None) -> dict:
    """Train one unimodal model, evaluate it, log it to MLflow and save it under
    <results_dir>/<run_name>/. Returns metrics.json as a dict."""
    if kind not in KINDS:
        raise ValueError(f"unknown kind {kind!r}")
    rule = report.decision_rule(topic=report.ENCODER_RULE_TOPIC) if kind in NEEDS_RULE \
        else None
    if kind == "text" and representation not in embed.REPRESENTATIONS:
        raise ValueError(f"--representation {embed.REPRESENTATIONS} is required for text")
    if kind == "radar" and encoder not in embed.RADAR_DIMS:
        raise ValueError(f"--encoder {sorted(embed.RADAR_DIMS)} is required for radar")
    final_dir = run_dir(cfg, run_name)
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} exists: choose another --run-name or pass --force")
    on_validation = check_windows(cfg, train, evaluate)
    checked = encoder_check(cfg, kind, encoder, evaluate, on_validation)
    reused = None
    if settings_from:
        reused = json.loads((run_dir(cfg, settings_from) / "settings.json").read_text(
            encoding="utf-8"))
        if not same_model(reused, kind, representation, encoder):
            raise ValueError(f"--settings-from {settings_from} is another model")
    if not on_validation and reused is None:
        raise ValueError("an evaluation window that is not validation needs --settings-from "
                         "(the number of epochs is never chosen on that window)")
    hp = {**DEFAULTS, **(reused["params"] if reused else {}), **(params or {})}
    gold = data.gold_version(cfg)
    work = final_dir.with_name(run_name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    dev = neural.device()
    mlflow = mlflow_setup(cfg, experiment)
    with Timer() as total, PeakMemory() as memory:
        say(f"run {run_name} ({kind}): train {train[0]} -> {train[1]}, evaluate {evaluate[0]} "
            f"-> {evaluate[1]} on {dev} | Gold {gold['gold_sha256']}")
        with_features = kind in NUMBER_KINDS
        train_rows = read_rows(cfg, train, with_features)
        eval_rows = read_rows(cfg, evaluate, with_features)
        prep, features, constant = None, [], []
        if with_features:
            features, constant = data.model_features(train_rows)
            prep = TabularPrep.fit(train_rows, number_columns(kind, features))
        seq_prep, seq_train, seq_eval = None, None, None
        if kind == "rotation":
            seq_prep, seq_train, seq_eval = sequence_inputs(cfg, train, evaluate, train_rows,
                                                            eval_rows)
        spec, tables = slot_tables(cfg, kind, representation, encoder)
        flight_units = (pd.read_parquet(units.units_dir(cfg) / "flight_units.parquet")
                        if spec else None)
        row_maps = {name: rows_of for name, (rows_of, _) in tables.items()}
        arrays_train = build_arrays(train_rows, prep, spec, flight_units, row_maps, seq_train)
        arrays_eval = build_arrays(eval_rows, prep, spec, flight_units, row_maps, seq_eval)
        torch_tables = neural.Tables({n: m for n, (_, m) in tables.items()}, dev) \
            if tables else None
        present = ({slot: float((arrays_train.slot_index[:, j] >= 0).mean())
                    for j, (slot, _) in enumerate(spec)} if spec else {})
        if seq_train is not None:
            lengths = seq_train[2]
            present = {"rotation": float((lengths > 0).mean())}
        say(f"rows: train {len(arrays_train):,}, evaluation {len(arrays_eval):,} | numbers "
            f"{0 if prep is None else len(prep.numeric_names)}, categories "
            f"{0 if prep is None else len(prep.categorical)}, slots {[s for s, _ in spec]}"
            + (f", rotation sequence (present {present['rotation']:.1%})" if seq_prep else ""))
        median = rules.constant_delay(train_rows["y_dep_delay"])
        late_rate = rules.constant_rate(train_rows["y_dep_del15"])
        mae_scale = metrics.mae(train_rows["y_dep_delay"], np.full(len(train_rows), median))
        sequence = (neural.RotationEncoder(len(seq_prep.numeric_names), seq_prep.n_statuses,
                                           seq_prep.n_airports, hidden=GRU_HIDDEN)
                    if seq_prep else None)
        net = neural.UnimodalNet(
            n_numbers=0 if arrays_train.numbers is None else arrays_train.numbers.shape[1],
            cardinalities=prep.cardinalities if prep else (),
            slot_dims=[torch_tables.dim(t) for _, t in spec], hidden=tuple(hp["hidden"]),
            dropout=hp["dropout"], median=median, late_rate=late_rate, sequence=sequence)
        preds = eval_rows[KEYS + LABEL_COLS].copy()
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            mlflow.set_tags({"phase": "3", "kind": kind, "on_validation": str(on_validation),
                             "settings_from": settings_from or ""})
            mlflow.log_params(_mlflow_params({
                "kind": kind, "representation": representation or "", "encoder": encoder or "",
                "train_start": train[0], "train_end": train[1], "eval_start": evaluate[0],
                "eval_end": evaluate[1], "train_rows": len(arrays_train),
                "eval_rows": len(arrays_eval), "device": str(dev), "seed": neural.SEED,
                "n_numbers": 0 if prep is None else len(prep.numeric_names),
                "early_stopping": "validation" if on_validation
                else f"fixed {reused['best_epoch']} epochs",
                "encoder_training_months": " -> ".join(checked["training_months"])
                if checked else "", **hp, **gold}))
            if rule:
                mlflow.log_text(rule, "selection_rule.md")
            fitted = neural.fit(net, arrays_train, arrays_eval, torch_tables, dev,
                                mae_scale=mae_scale, lr=hp["lr"], batch_size=hp["batch_size"],
                                weight_decay=hp["weight_decay"], max_epochs=hp["max_epochs"],
                                patience=hp["patience"],
                                fixed_epochs=None if on_validation else reused["best_epoch"],
                                log=say)
            for row in fitted.history:
                mlflow.log_metrics(_finite({k: v for k, v in row.items() if k != "epoch"}),
                                   step=row["epoch"])
            minutes, prob, emb_eval = neural.predict(fitted.net, arrays_eval, torch_tables,
                                                     dev, embeddings=True)
            preds["pred_delay"], preds["pred_late15"] = minutes, prob
            results = {
                "model": score_metrics(preds, "pred_delay", "pred_late15", True, cfg,
                                       on_validation),
                "groups": group_metrics(preds, "pred_delay", "pred_late15"),
                "reliability": metrics.reliability_table(preds["y_dep_del15"],
                                                         preds["pred_late15"])}
            if kind in EMBEDDING_KINDS and on_validation:   # per-flight embeddings, Phase 4
                _, _, emb_train = neural.predict(fitted.net, arrays_train, torch_tables, dev,
                                                 embeddings=True)
                save_flight_embeddings(work / "embeddings_train.parquet",
                                       train_rows["id_flight_key"], emb_train)
                save_flight_embeddings(work / "embeddings_validation.parquet",
                                       preds["id_flight_key"], emb_eval)
            m = results["model"]
            mlflow.log_metrics(_finite({k: m.get(k) for k in ("mae", "mae_late", "mae_storm",
                                                              "roc_auc", "pr_auc", "ece", "f1",
                                                              "cost_per_1000")}))
            settings = {"kind": kind, "representation": representation, "encoder": encoder,
                        "params": hp, "best_epoch": fitted.best_epoch,
                        "epochs": fitted.epochs, "history": fitted.history,
                        "settings_from": settings_from, "seed": neural.SEED,
                        "constants": {"median_delay_min": median, "late_rate": late_rate,
                                      "mae_scale": mae_scale}}
            inputs = {"features": features, "dropped_constant": constant,
                      "number_columns": number_columns(kind, features),
                      "prep": prep.to_dict() if prep else None,
                      "nan_means_none": prep.reported if prep else [],
                      "slots": [{"slot": s, "table": t} for s, t in spec],
                      "slot_present_share_train": present,
                      "text_encoder": embed.TEXT_ENCODER if kind == "text" else None,
                      "radar_encoder": encoder,
                      "sequence": None if seq_prep is None else {
                          "prep": seq_prep.to_dict(), "numbers": seq_prep.numeric_names,
                          "gru_hidden": GRU_HIDDEN, "max_legs": seq_prep.max_legs,
                          "legs_file": str(rotation.legs_file(cfg))}}
            report_json = {
                "run": {"name": run_name, "experiment": experiment, "mlflow_run_id": run_id,
                        "kind": kind, "representation": representation, "encoder": encoder,
                        "train": list(train), "evaluate": list(evaluate),
                        "on_validation": on_validation, "settings_from": settings_from,
                        "device": str(dev), "created": str(pd.Timestamp.now().floor("s"))},
                "gold": gold,
                "rows": {"train": len(arrays_train), "evaluate": len(arrays_eval),
                         "evaluate_days": int(eval_rows["id_date"].nunique())},
                "encoder_check": checked,
                "slot_present_share_train": present, **results,
                "training": {"best_epoch": fitted.best_epoch, "epochs": fitted.epochs,
                             "train_seconds": fitted.seconds}}
            preds.to_parquet(work / "predictions.parquet", index=False)
            torch.save(fitted.net.state_dict(), work / "model.pt")
            (work / "settings.json").write_text(json.dumps(to_json(settings), indent=2),
                                                encoding="utf-8")
            (work / "inputs.json").write_text(json.dumps(to_json(inputs), indent=2),
                                              encoding="utf-8")
            mlflow.log_artifact(str(work / "settings.json"))
    report_json["timing"] = {"total_seconds": total.seconds, "train_seconds": fitted.seconds}
    report_json["memory"] = {"peak_gb": memory.gb, "process_peak_gb": process_peak_gb(),
                             "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                             if dev.type == "cuda" else None}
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
    say(f"run {run_name} done in {total.seconds:.0f} s (best epoch {fitted.best_epoch}), peak "
        f"{memory.gb} GB: MAE {m['mae']:.2f} min, ROC-AUC {m['roc_auc']:.4f} -> {final_dir}")
    return report_json


# ---- command line -------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate one Phase 3 unimodal model.")
    p.add_argument("--kind", required=True, choices=KINDS)
    p.add_argument("--representation", choices=list(embed.REPRESENTATIONS), help="text only")
    p.add_argument("--encoder", choices=sorted(embed.RADAR_DIMS), help="radar only")
    p.add_argument("--experiment", default="phase3_unimodal")
    p.add_argument("--run-name", required=True)
    p.add_argument("--train-start")
    p.add_argument("--train-end")
    p.add_argument("--eval-start")
    p.add_argument("--eval-end")
    p.add_argument("--settings-from", help="reuse the number of epochs and settings of a run")
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    train_months = data.split_months(cfg, "train")
    eval_months = data.split_months(cfg, "validation")
    train = (args.train_start or train_months[0], args.train_end or train_months[-1])
    evaluate = (args.eval_start or eval_months[0], args.eval_end or eval_months[-1])
    train_unimodal(cfg, experiment=args.experiment, run_name=args.run_name, kind=args.kind,
                   train=train, evaluate=evaluate, representation=args.representation,
                   encoder=args.encoder, settings_from=args.settings_from, force=args.force)


if __name__ == "__main__":
    main()
