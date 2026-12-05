"""Phase 4 part 2: the equal-weight average, the thresholds of every model, and the freeze.

- average: the equal-weight average of XGBoost (main_2024_2025) and the chosen fusion
  (cross-attention, seed 2026) for the delay in minutes, the chance of 15+ min and the next leg
  (weights 0.5 / 0.5, fixed in advance, nothing tuned). Computed from the two models' saved
  validation predictions; written like a run so the reports read it as any other model.
- freeze: <results_dir>/phase4_freeze.json lists every model the test months will score (part
  3): run name, every file it needs with its SHA-256, the thresholds chosen on validation
  (best F1, cheapest cost) and its ECE, short settings, and which model is the production model
  (the production part of the fusion rule, applied by code in report_phase4). It also hashes the
  frozen encoder weights and the code. Superseded runs (first dropout version) and summer-window
  runs are not listed. The freeze reads saved results only: no data month is opened, and it
  refuses a model scored on anything but the validation months.

Usage (repo root, inside the venv):
    python -m src.models.production average
    python -m src.models.production freeze
    python -m src.models.production verify         (every listed file exists, hashes match)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.ingest.utils import REPO_ROOT, load_config
from src.models import (
    ablation,
    data,
    embed,
    fusion,
    metrics,
    radar_cnn,
    report,
    rules,
    xgb_embeddings,
)
from src.models.tracking import mlflow_setup, results_dir, run_dir
from src.models.train_baselines import (
    KEYS,
    _finite,
    group_metrics,
    say,
    score_metrics,
    to_json,
)

FUSION_RUN = fusion.default_run_name(ablation.ARCH, fusion.FusionSpec(), fusion.DECISION_SEED)
XGB_RUN = report.MAIN_RUN
AVERAGE_RUN = f"p4_average_xgb_{ablation.ARCH}_s{fusion.DECISION_SEED}_v{fusion.VERSION}"
WEIGHTS = {"xgboost": 0.5, "fusion": 0.5}          # fixed in advance (fusion rule)
FREEZE_FILE = "phase4_freeze.json"
PHASE2_MODELS = ("constant", "naive_upstream", "naive_buffer", "xgboost")
FRAME_COLUMNS = [*KEYS, *fusion.LABEL_COLS, *fusion.NEXT_COLS]
# the Phase 3 models scored on the test months (validation runs only, no summer twin)
PHASE3_RUNS = ("p3_tabular_mlp", "p3_text_raw", "p3_text_raw_stripped", "p3_text_decoded",
               "p3_weather_numbers", "p3_radar_resnet18", "p3_radar_small_cnn",
               "p3_radar_efficientnet_b0", "p3_radar_convnext_tiny", "p3_radar_numbers",
               "p3_rotation_gru", "p3_rotation_numbers")


# ---- one standard frame per model ---------------------------------------------------------------

def phase2_frame(preds: pd.DataFrame, nxt: pd.DataFrame, model: str) -> pd.DataFrame:
    """The standard frame of one Phase 2 model from the run's two prediction tables
    (predictions.parquet: one column per model; next_predictions.parquet: the next_label_ok
    rows)."""
    minutes, score, _ = {"constant": ("pred_constant_delay", "pred_constant_late", True),
                         "naive_upstream": ("pred_naive_upstream",) * 2 + (False,),
                         "naive_buffer": ("pred_naive_buffer",) * 2 + (False,),
                         "xgboost": ("pred_xgb_delay", "pred_xgb_late15", True)}[model]
    out = preds[KEYS + fusion.LABEL_COLS].copy()
    out["pred_delay"], out["pred_late15"] = preds[minutes], preds[score]
    column = {"constant": "pred_next_constant", "xgboost": "pred_next_xgb"}.get(model)
    labelled = out["id_flight_key"].isin(nxt["id_flight_key"])
    lookup = nxt.set_index("id_flight_key")
    out["next_label_ok"] = labelled.to_numpy()
    out["y_next_dep_delay"] = out["id_flight_key"].map(lookup["y_next_dep_delay"])
    out["y_next_dep_del15"] = out["id_flight_key"].map(lookup["y_next_dep_del15"])
    out["pred_next_delay"] = (out["id_flight_key"].map(lookup[column]) if column
                              else np.nan)
    return out


def standard_frame(preds: pd.DataFrame) -> pd.DataFrame:
    """The standard frame of a run that predicts one model (Phase 3, Phase 4, the average)."""
    out = preds[[c for c in FRAME_COLUMNS if c in preds.columns]
                + ["pred_delay", "pred_late15"]].copy()
    out["pred_next_delay"] = preds.get("pred_next_delay", np.nan)
    return out


def model_frame(cfg: dict, model: str, subdir: str = "") -> pd.DataFrame:
    """The validation predictions of one model in a standard frame: KEYS, labels, next-leg
    label, pred_delay, pred_late15, pred_next_delay (NaN where the model has none).
    model = a Phase 2 model of main_2024_2025 (constant, naive_upstream, naive_buffer, xgboost)
    or the name of a saved run (Phase 3, Phase 4, the average, XGBoost + embeddings).
    subdir='test': the test-month predictions of Phase 4 part 3 (<run>/test/)."""
    if model in PHASE2_MODELS:
        folder = run_dir(cfg, XGB_RUN) / subdir
        return phase2_frame(pd.read_parquet(folder / "predictions.parquet"),
                            pd.read_parquet(folder / "next_predictions.parquet"), model)
    return standard_frame(pd.read_parquet(run_dir(cfg, model) / subdir / "predictions.parquet"))


def aligned(base: pd.DataFrame, other: pd.DataFrame) -> pd.DataFrame:
    """`other` in the row order of `base`; stops unless both hold exactly the same flights."""
    a, b = base["id_flight_key"], other["id_flight_key"]
    if len(a) != len(b) or not a.is_unique or set(a) != set(b):
        raise ValueError("the two models were not scored on the same validation flights")
    return other.set_index("id_flight_key").loc[a].reset_index()


def average_frames(xgb: pd.DataFrame, net: pd.DataFrame, weights: dict = WEIGHTS
                   ) -> pd.DataFrame:
    """Weighted average of two models' predictions on the same flights (order of `xgb`): delay
    minutes, chance of 15+ min and next-leg minutes (NaN where either has no next-leg
    prediction)."""
    if abs(sum(weights.values()) - 1) > 1e-12:
        raise ValueError("the weights must add up to 1")
    net = aligned(xgb, net)
    out = xgb[[c for c in FRAME_COLUMNS if c in xgb.columns]].copy()
    w_x, w_n = weights["xgboost"], weights["fusion"]
    for col in ("pred_delay", "pred_late15", "pred_next_delay"):
        out[col] = w_x * xgb[col].to_numpy(dtype=float) + w_n * net[col].to_numpy(dtype=float)
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            digest.update(chunk)
    return digest.hexdigest()


def make_average(cfg: dict, *, force: bool = False, experiment: str = fusion.EXPERIMENT
                 ) -> dict:
    """Write the average as a run folder (predictions, metrics, settings, inputs) + one MLflow
    run. Nothing is trained or tuned."""
    final_dir = run_dir(cfg, AVERAGE_RUN)
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} exists: pass --force")
    sources = {"xgboost": run_dir(cfg, XGB_RUN), "fusion": run_dir(cfg, FUSION_RUN)}
    for folder in sources.values():
        run = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))["run"]
        if not run.get("on_validation", False):
            raise ValueError(f"{folder.name} was not scored on the validation split")
    xgb, net = model_frame(cfg, "xgboost"), model_frame(cfg, FUSION_RUN)
    preds = average_frames(xgb, net)
    fusion_settings = json.loads((sources["fusion"] / "settings.json").read_text(
        encoding="utf-8"))
    results = {
        "model": score_metrics(preds, "pred_delay", "pred_late15", True, cfg, True),
        "groups": group_metrics(preds, "pred_delay", "pred_late15"),
        "reliability": metrics.reliability_table(preds["y_dep_del15"], preds["pred_late15"]),
        "next_leg": fusion.next_leg_scores(
            preds, fusion_settings["constants"]["next_median_delay_min"])}
    files = {f"{name}/{file}": sha256(folder / file) for name, folder in sources.items()
             for file in ("predictions.parquet", "metrics.json")} | {
        "xgboost/next_predictions.parquet": sha256(sources["xgboost"]
                                                   / "next_predictions.parquet")}
    settings = {"kind": "equal-weight average", "weights": WEIGHTS,
                "sources": {"xgboost": XGB_RUN, "fusion": FUSION_RUN},
                "source_files_sha256": files,
                "note": "minutes, chance and next leg averaged with fixed weights; nothing "
                        "tuned"}
    report_json = {"run": {"name": AVERAGE_RUN, "experiment": experiment, "on_validation": True,
                           "evaluate": json.loads((sources["fusion"] / "metrics.json")
                                                  .read_text(encoding="utf-8"))["run"]
                           ["evaluate"], "created": str(pd.Timestamp.now().floor("s"))},
                   "rows": {"evaluate": len(preds),
                            "evaluate_days": int(preds["id_date"].nunique())},
                   **results}
    work = final_dir.with_name(AVERAGE_RUN + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    preds.to_parquet(work / "predictions.parquet", index=False)
    for file, content in (("settings.json", settings), ("inputs.json",
                          {"sources": settings["sources"], "weights": WEIGHTS}),
                          ("metrics.json", report_json)):
        (work / file).write_text(json.dumps(to_json(content), indent=2), encoding="utf-8")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    work.rename(final_dir)
    mlflow = mlflow_setup(cfg, experiment)
    with mlflow.start_run(run_name=AVERAGE_RUN):
        mlflow.set_tags({"phase": "4", "kind": "production_challenger", "model": "average"})
        mlflow.log_params({"xgboost_run": XGB_RUN, "fusion_run": FUSION_RUN,
                           "weights": json.dumps(WEIGHTS)})
        m = results["model"]
        mlflow.log_metrics(_finite({**{k: m.get(k) for k in (
            "mae", "mae_late", "mae_storm", "roc_auc", "pr_auc", "ece", "f1",
            "cost_per_1000")}, "next_mae": results["next_leg"]["mae"]}))
        mlflow.log_artifact(str(final_dir / "metrics.json"))
        report_json["run"]["mlflow_run_id"] = mlflow.active_run().info.run_id
    (final_dir / "metrics.json").write_text(json.dumps(to_json(report_json), indent=2),
                                            encoding="utf-8")
    say(f"{AVERAGE_RUN}: MAE {results['model']['mae']:.3f}, ROC-AUC "
        f"{results['model']['roc_auc']:.4f}, next-leg MAE {results['next_leg']['mae']:.3f} -> "
        f"{final_dir}")
    return report_json


# ---- thresholds ---------------------------------------------------------------------------------

def scores_of(cfg: dict, run: str, model: str | None = None) -> dict:
    """The validation scores saved with a model (metrics.json): Phase 2 models of the main run
    under 'models', every other run under 'model'."""
    m = json.loads((run_dir(cfg, run) / "metrics.json").read_text(encoding="utf-8"))
    return m["models"][model] if model else m["model"]


def thresholds_of(scores: dict) -> dict:
    """The thresholds chosen on validation and the calibration of one model."""
    missing = [k for k in ("threshold", "cost_threshold") if k not in scores]
    if missing:
        raise ValueError(f"no {missing} in the saved scores: thresholds are chosen on "
                         "validation when a model is scored there")
    return {"best_f1": scores["threshold"], "cheapest_cost": scores["cost_threshold"],
            "ece": scores.get("ece"), "precision": scores.get("precision"),
            "recall": scores.get("recall"), "f1": scores.get("f1"),
            "cost_per_1000": scores.get("cost_per_1000")}


# ---- the freeze ---------------------------------------------------------------------------------

def file_record(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: the freeze needs every file")
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": sha256(path)}


def check_validation_only(cfg: dict, run: str) -> None:
    """Stop if a run was scored on anything but the validation months."""
    info = json.loads((run_dir(cfg, run) / "metrics.json").read_text(encoding="utf-8"))["run"]
    months = data.split_months(cfg, "validation")
    evaluate = info.get("evaluate")
    if not evaluate or (evaluate[0], evaluate[-1]) != (months[0], months[-1]):
        raise ValueError(f"{run} was not scored on the validation months ({evaluate})")
    data.check_not_test(cfg, [evaluate[0], evaluate[-1]])


def run_files(cfg: dict, run: str, names) -> dict:
    folder = run_dir(cfg, run)
    return {name: file_record(folder / name) for name in names}


def encoder_records(cfg: dict) -> dict:
    """The frozen encoders the test units will need (part 3): weights files + radar scale."""
    hub = Path(torch.hub.get_dir()) / "checkpoints"
    out = {}
    for name in ("resnet18", "efficientnet_b0", "convnext_tiny"):
        out[name] = file_record(hub / Path(embed.imagenet_weights(name).url).name)
    snapshots = (Path.home() / ".cache" / "huggingface" / "hub"
                 / "models--sentence-transformers--all-MiniLM-L6-v2" / "snapshots")
    files = sorted(snapshots.glob("*/model.safetensors"))
    if len(files) != 1:
        raise FileNotFoundError(f"expected one MiniLM snapshot in {snapshots}, found "
                                f"{len(files)}")
    out["minilm"] = file_record(files[0])
    out["small_cnn"] = file_record(radar_cnn.encoder_file(cfg, "small_cnn"))
    out["radar_scale"] = file_record(embed.cache_dir(cfg) / "radar" / "scale.json")
    return out


def code_records() -> dict:
    """SHA-256 of the code that trains and scores the models (a record, not checked later)."""
    files = sorted([*REPO_ROOT.glob("src/**/*.py"), *REPO_ROOT.glob("sql/**/*.sql")])
    return {str(p.relative_to(REPO_ROOT)).replace("\\", "/"): sha256(p) for p in files}


def fusion_entry(cfg: dict, run: str, production: str | None) -> dict:
    settings = json.loads((run_dir(cfg, run) / "settings.json").read_text(encoding="utf-8"))
    spec = fusion.spec_of(settings)
    return {"run": run, "family": "phase4_fusion", "model": "fusion",
            "label": ablation.config_label(spec), "production": run == production,
            "files": run_files(cfg, run, ("model.pt", "settings.json", "inputs.json",
                                          "metrics.json")),
            "thresholds": thresholds_of(scores_of(cfg, run)),
            "settings": {"arch": settings["arch"], "modalities": list(spec.modalities),
                         "no_destination": spec.no_destination,
                         "drop_sources": list(spec.drop_sources), "seed": settings["seed"],
                         "version": settings.get("version"),
                         "best_epoch": settings["best_epoch"]},
            "needs": ["tabular" in spec.modalities and "gold",
                      "rotation" in spec.modalities and "rotation_legs",
                      "text" in spec.modalities and "minilm",
                      "radar" in spec.modalities and "resnet18"]}


def expected_fusion_runs() -> list[str]:
    """Every v2 fusion run the test will score: the 3 architectures x 3 seeds (part 1) and the
    part-2 configurations x 3 seeds."""
    part1 = [fusion.default_run_name(a, fusion.FusionSpec(), s) for a in fusion.ARCHITECTURES
             for s in fusion.SEEDS]
    part2 = [j.run for j in ablation.jobs()]
    return list(dict.fromkeys(part1 + part2))


def model_entries(cfg: dict, production: str) -> list[dict]:
    """Every model the test will score, with its files and thresholds. `production` = the run
    name of the production model, or 'xgboost' (main_2024_2025)."""
    entries = []
    xgb_settings = json.loads((run_dir(cfg, XGB_RUN) / "settings.json").read_text(
        encoding="utf-8"))
    for model in PHASE2_MODELS:
        files = ("metrics.json", "settings.json", "inputs.json")
        if model == "xgboost":
            files += ("models/delay.ubj", "models/late15.ubj", "models/next_delay.ubj")
        settings = ({t: {"setting": s["name"], "n_trees": s["n_trees"], "params": s["params"]}
                     for t, s in xgb_settings["chosen"].items()} if model == "xgboost" else
                    {"rule": model,
                     "turn_min": rules.TURN_MIN if model == "naive_buffer" else None})
        entries.append({"run": XGB_RUN, "family": "phase2", "model": model,
                        "label": report.MODEL_NAMES[model],
                        "production": model == production,
                        "files": run_files(cfg, XGB_RUN, files),
                        "thresholds": thresholds_of(scores_of(cfg, XGB_RUN, model)),
                        "settings": settings,
                        "needs": ["gold"]})
    emb = run_dir(cfg, xgb_embeddings.RUN)
    emb_settings = json.loads((emb / "settings.json").read_text(encoding="utf-8"))
    entries.append({"run": xgb_embeddings.RUN, "family": "phase4_production",
                    "model": "xgboost_embeddings",
                    "label": "XGBoost + compressed embeddings",
                    "production": production == xgb_embeddings.RUN,
                    "files": run_files(cfg, xgb_embeddings.RUN, (
                        "metrics.json", "settings.json", "inputs.json", "pca.npz",
                        "models/delay.ubj", "models/late15.ubj", "models/next_delay.ubj")),
                    "thresholds": thresholds_of(scores_of(cfg, xgb_embeddings.RUN)),
                    "settings": {t: {"setting": s["name"], "n_trees": s["n_trees"]}
                                 for t, s in emb_settings["chosen"].items()}
                    | {"n_components": emb_settings["n_components"]},
                    "needs": ["gold", "minilm", "resnet18"]})
    entries.append({"run": AVERAGE_RUN, "family": "phase4_production", "model": "average",
                    "label": "Average of XGBoost and the fusion",
                    "production": production == AVERAGE_RUN,
                    "files": run_files(cfg, AVERAGE_RUN, ("metrics.json", "settings.json")),
                    "thresholds": thresholds_of(scores_of(cfg, AVERAGE_RUN)),
                    "settings": {"weights": WEIGHTS, "sources": [XGB_RUN + ":xgboost",
                                                                 FUSION_RUN]},
                    "needs": [XGB_RUN + ":xgboost", FUSION_RUN]})
    for run in PHASE3_RUNS:
        settings = json.loads((run_dir(cfg, run) / "settings.json").read_text(encoding="utf-8"))
        entries.append({"run": run, "family": "phase3", "model": "unimodal",
                        "label": run, "production": run == production,
                        "files": run_files(cfg, run, ("model.pt", "settings.json",
                                                      "inputs.json", "metrics.json")),
                        "thresholds": thresholds_of(scores_of(cfg, run)),
                        "settings": {k: settings.get(k) for k in ("kind", "encoder",
                                                                  "representation",
                                                                  "best_epoch")},
                        "needs": []})
    for run in expected_fusion_runs():
        entries.append(fusion_entry(cfg, run, production))
    for e in entries:
        e["needs"] = [n for n in e["needs"] if n]
    return entries


def check_frozen_entries(entries: list[dict]) -> None:
    """Stop on a summer-window run, a superseded fusion run (first dropout version), a model
    listed twice, or anything but exactly one production model."""
    for e in entries:
        superseded = (e["family"] == "phase4_fusion"
                      and not e["run"].endswith(f"_v{fusion.VERSION}"))
        if e["run"].endswith("_summer") or superseded:
            raise ValueError(f"{e['run']} must not be frozen (summer window or superseded)")
    keys = [(e["run"], e["model"]) for e in entries]
    if len(keys) != len(set(keys)):
        raise ValueError("a model is listed twice")
    if sum(e["production"] for e in entries) != 1:
        raise ValueError(f"exactly one production model expected, got "
                         f"{[e['run'] for e in entries if e['production']]}")


def build_manifest(cfg: dict, production: str, rule_text: str) -> dict:
    """The freeze manifest (nothing is written): every model, its files and thresholds."""
    entries = model_entries(cfg, production)
    check_frozen_entries(entries)
    for run in {e["run"] for e in entries}:
        check_validation_only(cfg, run)
    return {
        "created": str(pd.Timestamp.now().floor("s")),
        "frozen_on": "validation (thresholds, settings, every choice)",
        "validation_months": data.split_months(cfg, "validation"),
        "test_months": data.split_months(cfg, "test"),
        "gold": data.gold_version(cfg),
        "costs": {"cost_missed_delay": cfg["cost_missed_delay"],
                  "cost_false_alarm": cfg["cost_false_alarm"]},
        "fusion_rule_sha256": hashlib.sha256(rule_text.encode("utf-8")).hexdigest(),
        "fusion_rule": rule_text,
        "production": next(e for e in entries if e["production"]) | {"files": None},
        "models": entries,
        "encoders": encoder_records(cfg),
        "code_sha256": code_records(),
    }


def verify_manifest(manifest: dict) -> list[str]:
    """Problems of a manifest: a listed file missing or with another SHA-256 ([] = all good)."""
    problems = []
    records = [r for e in manifest["models"] for r in e["files"].values()]
    records += list(manifest.get("encoders", {}).values())
    for r in records:
        path = Path(r["path"])
        if not path.exists():
            problems.append(f"missing: {path}")
        elif sha256(path) != r["sha256"]:
            problems.append(f"changed: {path}")
    return problems


def freeze(cfg: dict, *, force: bool = False) -> dict:
    """Apply the production part of the fusion rule by code, then write the freeze manifest."""
    from src.models import report_phase4

    path = results_dir(cfg) / FREEZE_FILE
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists: the freeze is written once (pass --force)")
    missing = [r for r in expected_fusion_runs()
               if not (run_dir(cfg, r) / "metrics.json").exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} fusion runs are not finished (first: "
                                f"{missing[0]}): run python -m src.models.ablation first")
    rule = report.decision_rule(report.LEARNING_LOG, topic=report.FUSION_RULE_TOPIC)
    decision = report_phase4.production_decision(cfg, rule)
    manifest = build_manifest(cfg, decision["run"], rule)
    manifest["production_rule"] = decision
    problems = verify_manifest(manifest)
    if problems:
        raise ValueError(f"the manifest does not verify: {problems[:3]}")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(to_json(manifest), indent=2), encoding="utf-8")
    tmp.replace(path)
    say(f"freeze: {len(manifest['models'])} models, production model {decision['label']} "
        f"-> {path}")
    return manifest


def read_freeze(cfg: dict) -> dict:
    return json.loads((results_dir(cfg) / FREEZE_FILE).read_text(encoding="utf-8"))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4 part 2: the average, the freeze manifest.")
    p.add_argument("action", choices=("average", "freeze", "verify"))
    p.add_argument("--force", action="store_true")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.action == "average":
        make_average(cfg, force=args.force)
    elif args.action == "freeze":
        freeze(cfg, force=args.force)
    else:
        problems = verify_manifest(read_freeze(cfg))
        say("every frozen file exists and matches its SHA-256" if not problems
            else f"{len(problems)} problems: {problems[:5]}")


if __name__ == "__main__":
    main()
