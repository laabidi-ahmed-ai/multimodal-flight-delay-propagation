"""Phase 2 baselines: train, evaluate, log to MLflow, save the results (step 2.4).

Usage (from the repo root, inside the venv):
    python -m src.models.train_baselines --experiment phase2_baselines --run-name main_2024_2025
    python -m src.models.train_baselines --experiment phase2_baselines --run-name train_2025_only \
        --train-start 2025-01 --train-end 2025-12 --settings-from main_2024_2025
    python -m src.models.train_baselines --experiment phase2_baselines --run-name summer_backtest \
        --train-start 2024-01 --train-end 2025-05 --eval-start 2025-06 --eval-end 2025-08 \
        --settings-from main_2024_2025          (add --no-weather for the run without weather)
    python -m src.models.train_baselines --experiment phase2_baselines --run-name main_chain_24h \
        --gold-dir chain_24h --settings-from main_2024_2025 --with-next-leg --with-importance
        (the 4 h vs 24 h chain check: same run on a Gold copy built with build_gold --gold-dir)

Defaults: training = config split train (2024-01 -> 2025-12), evaluation = config split
validation (2026-01 -> 2026-02), --sample-frac 0.25. To recompute the metrics of a finished run
from its saved predictions (after a metric is added or fixed; no training):
    python -m src.models.train_baselines --run-name main_2024_2025 --refresh-metrics

Every run goes through ONE function, train_and_evaluate:
- always: the constant and naive rules, then XGBoost for the delay in minutes (y_dep_delay)
  and for late >= 15 min (y_dep_del15), trained on ALL training rows;
- without --settings-from (the main run): first the settings search on a fixed sample of the
  training rows (--sample-frac, fixed seed), then also the propagation model (the next leg's
  delay), the swap-detail size check (leak_check: never a candidate model) and permutation
  importance;
- with --settings-from: the XGBoost settings of that run are reused (no search), so two runs
  differ only by their data. --with-next-leg adds the propagation model (saved settings) and
  --with-importance the permutation importance of the chance model (the main run does both,
  and the importance of the minutes model too); the leak check stays a main-run model.
- --gold-dir NAME reads the Gold copy <data_dir>/gold_variants/NAME/ instead of the real Gold
  (logged: folder, its SHA-256, its chain threshold).
Early stopping and the late threshold use the validation split only. When the evaluation window
is not the validation split (the summer backtest inside 2025), the number of trees of the
settings run is used and no threshold is chosen: nothing is selected on that window.

Writes <results_dir>/<run_name>/ (metrics.json, predictions.parquet, importance.csv,
search.csv, settings.json, inputs.json, models/) and one MLflow run with a nested run per model.
The test split is never read; nothing is written inside the repo; nothing is downloaded.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil

import numpy as np
import pandas as pd

from src.ingest.utils import load_config
from src.models import boosting, data, metrics, rules
from src.models.tracking import PeakMemory, mlflow_setup, process_peak_gb, run_dir
from src.transform.silver_io import Timer, months_between

SEED = boosting.SEED
FALSE_ALARM_COSTS = (0.1, 0.2, 0.5, 1.0)     # sensitivity table of the cost-style metric
N_REPEATS = 3                                # permutation importance: shuffles per input
KEYS = ["id_flight_key", "id_date", "id_origin", "aux_origin_storm_day", "aux_event_day"]
# rows of the results table: name -> (minutes column, score column, score is a probability)
MODELS = {
    "constant": ("pred_constant_delay", "pred_constant_late", True),
    "naive_upstream": ("pred_naive_upstream", "pred_naive_upstream", False),
    "naive_buffer": ("pred_naive_buffer", "pred_naive_buffer", False),
    "xgboost": ("pred_xgb_delay", "pred_xgb_late15", True),
    "xgboost_leak_check": ("pred_leak_delay", "pred_leak_late15", True),
}
GROUPINGS = {   # how the evaluation rows are split for "where is the model weaker?"
    "month": lambda p: p["id_date"].dt.strftime("%Y-%m"),
    "hub": lambda p: p["id_origin"].astype("str"),
    "event_day": lambda p: p["aux_event_day"].fillna("no event day"),
    "origin_weather": lambda p: pd.Series(np.where(p["aux_origin_storm_day"], "storm day",
                                                   "clear day"), index=p.index),
}


# ---- small helpers ------------------------------------------------------------------------------

def to_json(value):
    """numpy / pandas values -> plain JSON values; NaN and infinity -> null."""
    if isinstance(value, dict):
        return {str(k): to_json(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [to_json(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return to_json(value.to_dict(orient="records"))
    if hasattr(value, "item") and not isinstance(value, str):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, pd.Timestamp):
        return str(value)
    return value


def say(text: str) -> None:
    print(f"[{pd.Timestamp.now():%H:%M:%S}] {text}", flush=True)


def task_score(task: boosting.Task, y, pred) -> float:
    """The validation score of a task: MAE (minutes) or ROC-AUC."""
    return metrics.roc_auc(y, pred) if task.metric == "auc" else metrics.mae(y, pred)


def _mlflow_params(params: dict) -> dict:
    return {k: str(v)[:500] for k, v in params.items()}


def _finite(values: dict) -> dict:
    return {k: float(v) for k, v in values.items()
            if isinstance(v, int | float) and not isinstance(v, bool) and math.isfinite(v)}


# ---- reading and checking -----------------------------------------------------------------------

def check_windows(cfg: dict, train: tuple[str, str], evaluate: tuple[str, str]) -> bool:
    """Time split only: training must end before the evaluation window starts. Returns True
    when the evaluation window is exactly the validation split (early stopping allowed)."""
    if not train[0] <= train[1] < evaluate[0] <= evaluate[1]:
        raise ValueError(f"time split broken: train {train} must end before evaluation "
                         f"{evaluate} starts (Golden rule 3)")
    data.check_not_test(cfg, months_between(*train) + months_between(*evaluate))
    return months_between(*evaluate) == data.split_months(cfg, "validation")


def load_data(cfg: dict, train: tuple[str, str], evaluate: tuple[str, str], leak_check: bool,
              gold_variant: str | None = None):
    """Training and evaluation rows with the text inputs as categories fitted on TRAIN, from
    the real Gold or the Gold copy gold_variant."""
    train_rows = data.load_rows(cfg, *train, leak_check=leak_check, variant=gold_variant)
    eval_rows = data.load_rows(cfg, *evaluate, leak_check=leak_check, variant=gold_variant)
    text_cols = [*data.CATEGORICAL, *(["aux_prev_break_reason_sched"] if leak_check else [])]
    levels = data.fit_categories(train_rows, text_cols)
    unseen = data.unseen_levels(eval_rows, levels)
    return (data.apply_categories(train_rows, levels), data.apply_categories(eval_rows, levels),
            levels, unseen)


def read_settings(cfg: dict, run_name: str) -> dict:
    path = run_dir(cfg, run_name) / "settings.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run the main run first (without "
                                "--settings-from)")
    return json.loads(path.read_text(encoding="utf-8"))


# ---- the models ---------------------------------------------------------------------------------

def add_rules(mlflow, preds: pd.DataFrame, train_rows: pd.DataFrame,
              eval_rows: pd.DataFrame) -> dict:
    """Constant and naive predictions on the evaluation rows (one nested MLflow run each).
    Returns the two training constants."""
    constants = {"median_delay_min": rules.constant_delay(train_rows["y_dep_delay"]),
                 "late_rate": rules.constant_rate(train_rows["y_dep_del15"])}
    preds["pred_constant_delay"] = constants["median_delay_min"]
    preds["pred_constant_late"] = constants["late_rate"]
    preds["pred_naive_upstream"] = rules.upstream_delay(eval_rows)
    preds["pred_naive_buffer"] = rules.upstream_with_buffer(eval_rows)
    y, y15 = preds["y_dep_delay"], preds["y_dep_del15"]
    for name in ("constant", "naive_upstream", "naive_buffer"):
        minutes_col, score_col, _ = MODELS[name]
        with mlflow.start_run(run_name=name, nested=True):
            mlflow.set_tags({"kind": "rule"})
            if name == "constant":
                mlflow.log_params(_mlflow_params(constants))
            if name == "naive_buffer":
                mlflow.log_params({"turn_min": rules.TURN_MIN})
            mlflow.log_metrics(_finite({"mae": metrics.mae(y, preds[minutes_col]),
                                        "roc_auc": metrics.roc_auc(y15, preds[score_col])}))
    return constants


def fit_task(mlflow, name: str, task_name: str, setting: dict, base_features: list[str],
             train_rows: pd.DataFrame, eval_rows: pd.DataFrame, *, early_stop: bool,
             n_rounds: int | None = None, kind: str = "full", leak_check: bool = False,
             extra_params: dict | None = None):
    """Train one XGBoost model in a nested MLflow run; return (model, predictions on the
    evaluation rows of the task, info)."""
    task = boosting.TASKS[task_name]
    cols = boosting.setting_features(base_features, setting)
    if leak_check:
        cols += list(data.LEAK_CHECK_COLUMNS)
    data.check_inputs(cols, leak_check=leak_check)
    params = boosting.setting_params(setting)
    train_part = train_rows if task.rows == "label_ok" else train_rows[train_rows[task.rows]]
    eval_part = eval_rows if task.rows == "label_ok" else eval_rows[eval_rows[task.rows]]
    with mlflow.start_run(run_name=name, nested=True):
        mlflow.set_tags({"kind": kind, "task": task_name, "leak_check": str(leak_check).lower()})
        mlflow.log_params(_mlflow_params({
            "setting": setting["name"], "x_dest": setting["x_dest"], **params,
            "objective": task.objective, "label": task.label, "train_rows": len(train_part),
            "eval_rows": len(eval_part), "n_features": len(cols),
            "early_stopping": "validation" if early_stop else f"fixed {n_rounds} trees",
            **(extra_params or {})}))
        mlflow.log_dict({"features": cols}, "features.json")
        with Timer() as timer, PeakMemory() as memory:
            model = boosting.fit(train_part[cols], train_part[task.label], task, params,
                                 eval_x=eval_part[cols] if early_stop else None,
                                 eval_y=eval_part[task.label] if early_stop else None,
                                 n_rounds=n_rounds)
        pred = boosting.predict(model, eval_part[cols])
        info = {"name": name, "task": task_name, "setting": setting["name"],
                "x_dest": setting["x_dest"], "max_depth": setting["max_depth"],
                "score_metric": task.metric,
                "score": task_score(task, eval_part[task.label], pred),
                "n_trees": boosting.n_trees(model), "train_rows": len(train_part),
                "n_features": len(cols), "train_seconds": timer.seconds,
                "peak_memory_gb": memory.gb}
        mlflow.log_metrics(_finite({f"validation_{task.metric}": info["score"],
                                    "n_trees": info["n_trees"],
                                    "train_seconds": info["train_seconds"],
                                    "peak_memory_gb": info["peak_memory_gb"]}))
    say(f"{name}: {task.metric} {info['score']:.4f}, {info['n_trees']} trees, "
        f"{info['train_seconds']:.0f} s, peak {info['peak_memory_gb']} GB")
    return model, pred, info


def run_search(mlflow, train_rows: pd.DataFrame, eval_rows: pd.DataFrame,
               features: list[str], sample_frac: float) -> pd.DataFrame:
    """The 6 settings x 2 tasks on a fixed sample of the training rows, early stopping on
    validation. One row per (task, setting)."""
    sample = train_rows.iloc[data.sample_index(len(train_rows), sample_frac, SEED)]
    say(f"search on {len(sample):,} training rows ({sample_frac:.0%} sample, seed {SEED})")
    found = []
    for task_name in ("delay", "late15"):
        for setting in boosting.SEARCH:
            _, _, info = fit_task(mlflow, f"search_{task_name}_{setting['name']}", task_name,
                                  setting, features, sample, eval_rows, early_stop=True,
                                  kind="search", extra_params={"sample_frac": sample_frac,
                                                               "sample_seed": SEED})
            found.append(info)
    return pd.DataFrame(found)


def choose_settings(search: pd.DataFrame) -> dict:
    """The best setting of each task on validation (lowest MAE / highest ROC-AUC)."""
    chosen = {}
    for task_name, rows in search.groupby("task"):
        task = boosting.TASKS[task_name]
        best = rows.loc[rows["score"].idxmax() if task.maximize else rows["score"].idxmin()]
        chosen[task_name] = next(s for s in boosting.SEARCH if s["name"] == best["setting"])
    return chosen


# ---- evaluation ---------------------------------------------------------------------------------

def _subset_metrics(part: pd.DataFrame, minutes_col: str, score_col: str) -> dict:
    y15 = part["y_dep_del15"]
    return {"rows": len(part), "late_share": float(y15.mean()),
            "mae": metrics.mae(part["y_dep_delay"], part[minutes_col]),
            "mae_late": metrics.mae(part["y_dep_delay"], part[minutes_col], y15.eq(1)),
            "roc_auc": metrics.roc_auc(y15, part[score_col])}


def group_metrics(preds: pd.DataFrame, minutes_col: str, score_col: str) -> list[dict]:
    """The metrics on every row, without the event days, and per month / hub / event day /
    origin storm day."""
    rows = [{"grouping": "all", "group": "all",
             **_subset_metrics(preds, minutes_col, score_col)},
            {"grouping": "event_day", "group": "without event days",
             **_subset_metrics(preds[preds["aux_event_day"].isna()], minutes_col, score_col)}]
    for grouping, key_of in GROUPINGS.items():
        keys = key_of(preds)
        for key, index in keys.groupby(keys).indices.items():
            rows.append({"grouping": grouping, "group": str(key),
                         **_subset_metrics(preds.iloc[index], minutes_col, score_col)})
    return rows


def model_metrics(preds: pd.DataFrame, name: str, cfg: dict, with_threshold: bool) -> dict:
    """Every metric of one model on the evaluation rows. The threshold (best F1) is chosen on
    these rows, so it is computed only when they are the validation split."""
    return score_metrics(preds, *MODELS[name], cfg, with_threshold)


def score_metrics(preds: pd.DataFrame, minutes_col: str, score_col: str, is_probability: bool,
                  cfg: dict, with_threshold: bool) -> dict:
    """model_metrics for any pair of prediction columns (also used by the Phase 3 models)."""
    y, y15, score = preds["y_dep_delay"], preds["y_dep_del15"], preds[score_col]
    out = metrics.minutes_metrics(y, preds[minutes_col], y15.eq(1),
                                  preds["aux_origin_storm_day"])
    out.update(roc_auc=metrics.roc_auc(y15, score), pr_auc=metrics.pr_auc(y15, score),
               ece=metrics.ece(y15, score) if is_probability else None)
    if with_threshold:
        out.update(metrics.at_threshold(y15, score, metrics.best_f1_threshold(y15, score)))
        # the cost-style metric: the cheapest threshold for the stated costs (on validation)
        c_miss, c_fa = cfg["cost_missed_delay"], cfg["cost_false_alarm"]
        out["cost_threshold"] = metrics.best_cost_threshold(y15, score, c_miss, c_fa)
        out["cost_per_1000"] = metrics.alert_cost(y15, score >= out["cost_threshold"],
                                                  c_miss, c_fa)
    return out


def evaluate_run(preds: pd.DataFrame, cfg: dict, with_threshold: bool) -> dict:
    """Every metric of a run from its predictions only (nothing is retrained)."""
    present = [m for m in MODELS if MODELS[m][0] in preds.columns]
    out = {"models": {m: model_metrics(preds, m, cfg, with_threshold) for m in present},
           "groups": {m: group_metrics(preds, *MODELS[m][:2]) for m in present},
           "reliability": {m: metrics.reliability_table(preds["y_dep_del15"],
                                                        preds[MODELS[m][1]])
                           for m in present if MODELS[m][2]}}
    if with_threshold:
        scores = {m: preds[MODELS[m][1]] for m in ("naive_upstream", "xgboost")}
        out["cost_sensitivity"] = metrics.cost_sensitivity(
            preds["y_dep_del15"], scores, cfg["cost_missed_delay"], FALSE_ALARM_COSTS)
    return out


def next_leg_metrics(next_preds: pd.DataFrame) -> dict:
    """Propagation: MAE on the next leg's delay, on its late flights, ROC-AUC of the minutes."""
    y, y15 = next_preds["y_next_dep_delay"], next_preds["y_next_dep_del15"]
    return {name: {"rows": len(next_preds), "mae": metrics.mae(y, next_preds[col]),
                   "mae_late": metrics.mae(y, next_preds[col], y15.eq(1)),
                   "roc_auc": metrics.roc_auc(y15, next_preds[col])}
            for name, col in (("constant", "pred_next_constant"), ("xgboost", "pred_next_xgb"))}


IMPORTANCE_TASKS = (("late15", "auc_drop", True), ("delay", "mae_increase_min", False))


def importance_table(models: dict, base_features: list[str], chosen: dict,
                     eval_rows: pd.DataFrame, tasks=("late15", "delay")) -> pd.DataFrame:
    """Permutation importance on the evaluation rows (ROC-AUC drop of the late model, MAE
    increase of the minutes model) next to the gain importance of the same models. tasks:
    which models (the chance model 'late15' always comes first: the table is sorted by it)."""
    if "late15" not in tasks:
        raise ValueError("the importance table is sorted by the chance model: include 'late15'")
    parts = []
    for task_name, column, higher_is_better in IMPORTANCE_TASKS:
        if task_name not in tasks:
            continue
        task = boosting.TASKS[task_name]
        cols = boosting.setting_features(base_features, chosen[task_name])
        score_fn = metrics.roc_auc if higher_is_better else metrics.mae
        with Timer() as timer:
            perm = boosting.permutation_importance(models[task_name], eval_rows[cols],
                                                   eval_rows[task.label], score_fn,
                                                   higher_is_better, n_repeats=N_REPEATS)
        say(f"permutation importance {task_name}: {len(cols)} inputs x {N_REPEATS}, "
            f"{timer.seconds:.0f} s")
        gain = boosting.gain_importance(models[task_name])
        perm = perm.rename(columns={"importance": column, "importance_std": f"{column}_std"})
        perm[f"gain_{task_name}"] = perm["feature"].map(gain).fillna(0.0)
        parts.append(perm.set_index("feature"))
    table = parts[0]
    for part in parts[1:]:
        table = table.join(part, how="outer")
    table = table.reset_index()
    return table.sort_values("auc_drop", ascending=False, ignore_index=True)


# ---- the one function ---------------------------------------------------------------------------

def train_and_evaluate(cfg: dict, *, experiment: str, run_name: str, train: tuple[str, str],
                       evaluate: tuple[str, str], sample_frac: float = 0.25,
                       settings_from: str | None = None, no_weather: bool = False,
                       force: bool = False, gold_variant: str | None = None,
                       with_next_leg: bool = False, with_importance: bool = False) -> dict:
    """Train every model of a run, evaluate it on the evaluation window, log it to MLflow and
    save it under <results_dir>/<run_name>/. Returns metrics.json as a dict.
    gold_variant: read the Gold copy <data_dir>/gold_variants/<name>/ (None = the real Gold).
    with_next_leg / with_importance: in a run with settings_from, also the propagation model
    and the permutation importance of the chance model (always done by the main run)."""
    final_dir = run_dir(cfg, run_name)
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} exists: choose another --run-name or pass --force")
    on_validation = check_windows(cfg, train, evaluate)
    reused = read_settings(cfg, settings_from) if settings_from else None
    main = reused is None
    if main and not on_validation:
        raise ValueError("the settings search needs the validation split as evaluation window "
                         "(early stopping and choices on validation only)")
    gold = data.gold_version(cfg, gold_variant)       # before any work: a mixed folder stops here
    work = final_dir.with_name(run_name + ".part")       # renamed only when everything is saved
    shutil.rmtree(work, ignore_errors=True)
    (work / "models").mkdir(parents=True)
    mlflow = mlflow_setup(cfg, experiment)
    full_runs: dict[str, dict] = {}
    with Timer() as total, PeakMemory() as memory:
        say(f"run {run_name}: train {train[0]} -> {train[1]}, evaluate {evaluate[0]} -> "
            f"{evaluate[1]} | Gold {gold['gold_dir']} {gold['gold_sha256']}, chain threshold "
            f"{gold['chain_break_ground_time_hours']} h")
        train_rows, eval_rows, levels, unseen = load_data(cfg, train, evaluate, leak_check=main,
                                                          gold_variant=gold_variant)
        features, constant = data.model_features(train_rows, drop_weather=no_weather)
        say(f"rows: train {len(train_rows):,}, evaluation {len(eval_rows):,} | "
            f"{len(features)} inputs, constant in train (dropped): {constant}")
        preds = eval_rows[KEYS + ["y_dep_delay", "y_dep_del15"]].copy()
        with mlflow.start_run(run_name=run_name) as parent:
            parent_id = parent.info.run_id
            mlflow.set_tags({"phase": "2", "step": "2.4", "kind": "run",
                             "settings_from": settings_from or "search",
                             "gold_dir": gold["gold_dir"]})
            mlflow.log_params(_mlflow_params({
                "train_start": train[0], "train_end": train[1], "eval_start": evaluate[0],
                "eval_end": evaluate[1], "train_rows": len(train_rows),
                "eval_rows": len(eval_rows), "eval_days": eval_rows["id_date"].nunique(),
                "n_features": len(features), "dropped_constant": constant,
                "no_weather": no_weather, "sample_frac": sample_frac if main else "",
                "seed": SEED, "settings_from": settings_from or "",
                "with_next_leg": main or with_next_leg,
                "with_importance": main or with_importance,
                "early_stopping": "validation" if on_validation else "fixed trees", **gold}))
            mlflow.log_dict({"features": features, "dropped_constant": constant,
                             "categories": levels}, "inputs.json")

            constants = add_rules(mlflow, preds, train_rows, eval_rows)
            search = None
            if main:
                search = run_search(mlflow, train_rows, eval_rows, features, sample_frac)
                chosen = choose_settings(search)
                chosen["next_delay"] = chosen["delay"]       # same objective, same settings
            else:   # the saved settings (with their XGBoost parameters) of the settings run
                chosen = {t: {k: s[k] for k in ("name", "x_dest", "max_depth", "params")}
                          for t, s in reused["chosen"].items()}
            models = {}
            for task_name, column in (("delay", "pred_xgb_delay"), ("late15", "pred_xgb_late15")):
                fixed = None if on_validation else reused["chosen"][task_name]["n_trees"]
                model, pred, info = fit_task(mlflow, f"xgb_{task_name}", task_name,
                                             chosen[task_name], features, train_rows,
                                             eval_rows, early_stop=on_validation,
                                             n_rounds=fixed)
                models[task_name], preds[column], full_runs[task_name] = model, pred, info
            next_preds = importance = None
            if main or with_next_leg:
                fixed = None if on_validation else reused["chosen"]["next_delay"]["n_trees"]
                model, pred, info = fit_task(mlflow, "xgb_next_delay", "next_delay",
                                             chosen["next_delay"], features, train_rows,
                                             eval_rows, early_stop=on_validation,
                                             n_rounds=fixed)
                models["next_delay"], full_runs["next_delay"] = model, info
                next_rows = eval_rows["next_label_ok"].to_numpy()
                next_preds = eval_rows.loc[next_rows, KEYS + ["y_next_dep_delay",
                                                              "y_next_dep_del15"]].copy()
                next_preds["pred_next_constant"] = rules.constant_delay(
                    train_rows.loc[train_rows["next_label_ok"], "y_next_dep_delay"])
                next_preds["pred_next_xgb"] = pred
            if main:
                for task_name, column in (("delay", "pred_leak_delay"),
                                          ("late15", "pred_leak_late15")):
                    model, pred, info = fit_task(mlflow, f"leak_check_{task_name}", task_name,
                                                 chosen[task_name], features, train_rows,
                                                 eval_rows, early_stop=True, kind="leak_check",
                                                 leak_check=True)
                    models[f"leak_check_{task_name}"], preds[column] = model, pred
                    full_runs[f"leak_check_{task_name}"] = info
            if main or with_importance:
                importance = importance_table(models, features, chosen, eval_rows,
                                              tasks=("late15", "delay") if main else ("late15",))

            results = evaluate_run(preds, cfg, with_threshold=on_validation)
            settings = {
                "source_run": settings_from or run_name,
                "sample_frac": sample_frac if main else reused.get("sample_frac"),
                "seed": SEED, "base_params": boosting.BASE_PARAMS,
                "chosen": {t: {**chosen[t], "params": boosting.setting_params(chosen[t]),
                               "n_trees": full_runs[t]["n_trees"] if t in full_runs
                               else reused["chosen"][t]["n_trees"]}
                           for t in chosen}}
            report = {
                "run": {"name": run_name, "experiment": experiment, "mlflow_run_id": parent_id,
                        "train": list(train),
                        "evaluate": list(evaluate), "on_validation": on_validation,
                        "settings_from": settings_from, "no_weather": no_weather,
                        "sample_frac": sample_frac if main else None, "seed": SEED,
                        "gold_dir": gold["gold_dir"],
                        "with_next_leg": main or with_next_leg,
                        "with_importance": main or with_importance,
                        "created": str(pd.Timestamp.now().floor("s"))},
                "gold": gold,
                "rows": {"train": len(train_rows), "evaluate": len(eval_rows),
                         "train_late_share": float(train_rows["y_dep_del15"].mean()),
                         "evaluate_late_share": float(eval_rows["y_dep_del15"].mean()),
                         "evaluate_days": int(eval_rows["id_date"].nunique()),
                         "train_next": int(train_rows["next_label_ok"].sum()),
                         "evaluate_next": int(eval_rows["next_label_ok"].sum())},
                "inputs": {"n": len(features), "dropped_constant": constant,
                           "unseen_levels_in_evaluation": unseen},
                "constants": constants, **results,
                "next_leg": next_leg_metrics(next_preds) if next_preds is not None else None,
                "chosen": {t: chosen[t]["name"] for t in chosen},
                "full_runs": full_runs,
            }
            # ---- save everything, then log the small files to MLflow ----
            preds.to_parquet(work / "predictions.parquet", index=False)
            if next_preds is not None:
                next_preds.to_parquet(work / "next_predictions.parquet", index=False)
            if importance is not None:
                importance.to_csv(work / "importance.csv", index=False)
            if search is not None:
                search.to_csv(work / "search.csv", index=False)
            for name, model in models.items():
                model.save_model(work / "models" / f"{name}.ubj")
            inputs = {"features": features, "dropped_constant": constant,
                      "features_per_model": {t: boosting.setting_features(features, chosen[t])
                                             for t in chosen},
                      "leak_check_columns": list(data.LEAK_CHECK_COLUMNS) if main else [],
                      "categories": levels, "unseen_levels_in_evaluation": unseen,
                      "nan_means_none": [c for c in features
                                         if "gust" in c or "ceiling" in c]}
            (work / "settings.json").write_text(json.dumps(to_json(settings), indent=2),
                                                encoding="utf-8")
            (work / "inputs.json").write_text(json.dumps(to_json(inputs), indent=2),
                                              encoding="utf-8")
            for name in ("search.csv", "importance.csv", "settings.json"):
                if (work / name).exists():
                    mlflow.log_artifact(str(work / name))
            xgb_scores = results["models"]["xgboost"]
            mlflow.log_metrics(_finite({f"{m}_{k}": v for m, vals in results["models"].items()
                                        for k, v in vals.items()
                                        if k in ("mae", "mae_late", "mae_storm", "roc_auc",
                                                 "pr_auc", "f1", "ece", "cost_per_1000")}))
            say(f"XGBoost on evaluation: MAE {xgb_scores['mae']:.2f} min, ROC-AUC "
                f"{xgb_scores['roc_auc']:.4f}")
    report["timing"] = {"total_seconds": total.seconds,
                        **{f"{k}_train_seconds": v["train_seconds"] for k, v in full_runs.items()}}
    report["memory"] = {"peak_gb": memory.gb, "process_peak_gb": process_peak_gb()}
    (work / "metrics.json").write_text(json.dumps(to_json(report), indent=2), encoding="utf-8")
    if final_dir.exists():                    # only reached with --force
        shutil.rmtree(final_dir)
    work.rename(final_dir)
    with mlflow.start_run(run_id=parent_id):      # reopen the run: totals known only now
        mlflow.log_metrics({"total_seconds": total.seconds, "peak_memory_gb": memory.gb})
        mlflow.log_artifact(str(final_dir / "metrics.json"))
        mlflow.set_tag("results_dir", str(final_dir))
    for key, info in full_runs.items():
        say(f"full run {key}: {info['train_seconds']:.0f} s ({info['n_trees']} trees, "
            f"{info['train_rows']:,} rows, peak {info['peak_memory_gb']} GB)")
    say(f"run {run_name} done in {total.seconds:.0f} s, peak memory {memory.gb} GB -> "
        f"{final_dir}")
    return report


def refresh_metrics(cfg: dict, run_name: str) -> dict:
    """Recompute every metric of a finished run from its SAVED predictions (no training), for
    a metric added or fixed after the models were trained. The new numbers replace the old
    ones in metrics.json and are logged again to the run's MLflow run when its id is known."""
    folder = run_dir(cfg, run_name)
    report = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
    preds = pd.read_parquet(folder / "predictions.parquet")
    report.update(to_json(evaluate_run(preds, cfg, report["run"]["on_validation"])))
    if (folder / "next_predictions.parquet").exists():
        report["next_leg"] = to_json(next_leg_metrics(
            pd.read_parquet(folder / "next_predictions.parquet")))
    report["run"]["metrics_refreshed"] = str(pd.Timestamp.now().floor("s"))
    (folder / "metrics.json").write_text(json.dumps(to_json(report), indent=2),
                                         encoding="utf-8")
    run_id, experiment = report["run"].get("mlflow_run_id"), report["run"].get("experiment")
    if run_id:
        mlflow = mlflow_setup(cfg, experiment)
        with mlflow.start_run(run_id=run_id):
            mlflow.log_metrics(_finite({f"{m}_{k}": v for m, vals in report["models"].items()
                                        for k, v in vals.items()
                                        if k in ("mae", "mae_late", "mae_storm", "roc_auc",
                                                 "pr_auc", "f1", "ece", "cost_per_1000")}))
            mlflow.log_artifact(str(folder / "metrics.json"))
    say(f"metrics of {run_name} recomputed from its saved predictions")
    return report


# ---- command line -------------------------------------------------------------------------------

def default_run_name(train, evaluate, no_weather: bool) -> str:
    name = f"train_{train[0]}_{train[1]}__eval_{evaluate[0]}_{evaluate[1]}"
    return name + ("__no_weather" if no_weather else "")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate the Phase 2 baselines.")
    p.add_argument("--experiment", help="MLflow experiment name (required to train)")
    p.add_argument("--run-name", help="folder name under results_dir (and MLflow run name)")
    p.add_argument("--train-start", help="first training month YYYY-MM (default: config)")
    p.add_argument("--train-end", help="last training month YYYY-MM (default: config)")
    p.add_argument("--eval-start", help="first evaluation month (default: validation split)")
    p.add_argument("--eval-end", help="last evaluation month (default: validation split)")
    p.add_argument("--sample-frac", type=float, default=0.25,
                   help="share of the training rows used by the settings search (fixed seed)")
    p.add_argument("--settings-from", help="reuse the XGBoost settings of this run (no search)")
    p.add_argument("--no-weather", action="store_true",
                   help="drop the weather inputs (x_o_ / x_d_: METAR, TAF, radar)")
    p.add_argument("--force", action="store_true", help="replace an existing run folder")
    p.add_argument("--gold-dir", metavar="NAME",
                   help="read the Gold copy <data_dir>/gold_variants/NAME/ (default: the real "
                        "Gold, <data_dir>/gold/)")
    p.add_argument("--with-next-leg", action="store_true",
                   help="with --settings-from: also train the next-leg (propagation) model")
    p.add_argument("--with-importance", action="store_true",
                   help="with --settings-from: also the permutation importance of the chance "
                        "model")
    p.add_argument("--refresh-metrics", action="store_true",
                   help="only recompute the metrics of the finished run --run-name from its "
                        "saved predictions (no training)")
    args = p.parse_args(argv)
    if args.refresh_metrics and not args.run_name:
        p.error("--refresh-metrics needs --run-name")
    if not args.refresh_metrics and not args.experiment:
        p.error("--experiment is required to train")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.refresh_metrics:
        refresh_metrics(cfg, args.run_name)
        return
    train_months, eval_months = data.split_months(cfg, "train"), data.split_months(cfg,
                                                                                   "validation")
    train = (args.train_start or train_months[0], args.train_end or train_months[-1])
    evaluate = (args.eval_start or eval_months[0], args.eval_end or eval_months[-1])
    train_and_evaluate(cfg, experiment=args.experiment,
                       run_name=args.run_name or default_run_name(train, evaluate,
                                                                  args.no_weather),
                       train=train, evaluate=evaluate, sample_frac=args.sample_frac,
                       settings_from=args.settings_from, no_weather=args.no_weather,
                       force=args.force, gold_variant=args.gold_dir,
                       with_next_leg=args.with_next_leg, with_importance=args.with_importance)


if __name__ == "__main__":
    main()
