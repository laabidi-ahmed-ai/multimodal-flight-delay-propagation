"""Tables and charts of notebooks 04 and 04b, read from the SAVED results of the training
command (python -m src.models.train_baselines). Nothing here trains a model: every function
reads <results_dir>/<run>/ (metrics.json, predictions.parquet, ...) and formats it.

Numbers are rounded for reading: minutes 1 decimal, ROC-AUC / PR-AUC / F1 3 decimals,
percentages 1 decimal. Colours: one per split everywhere (train blue, validation orange,
test green).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingest.utils import REPO_ROOT, load_config
from src.models import metrics
from src.models.boosting import SEARCH
from src.models.tracking import run_dir

MAIN_RUN = "main_2024_2025"                       # train 2024-01 -> 2025-12, search, all models
ONE_YEAR_RUN = "train_2025_only"                  # train 2025 only, settings of MAIN_RUN
SUMMER_RUN = "summer_backtest"                    # train 2024-01 -> 2025-05, evaluate 2025-06..08
SUMMER_NO_WEATHER_RUN = "summer_backtest_no_weather"
SPLIT_COLORS = {"train": "tab:blue", "validation": "tab:orange", "test": "tab:green"}
LEARNING_LOG = REPO_ROOT / "docs" / "learning_log.md"
RULE_TOPIC = "1-year vs 2-year"
ENCODER_RULE_TOPIC = "encoder"     # Phase 3: the selection rule of the image and text encoders
FUSION_RULE_TOPIC = "fusion"       # Phase 4: the rule of the fusion choices (architecture, model)
N_BOOT = 1000

MODEL_NAMES = {"constant": "Constant (training median / share late)",
               "naive_upstream": "Naive upstream (known delay of the aircraft)",
               "naive_buffer": "Naive upstream + ground-time buffer",
               "xgboost": "XGBoost (minutes + chance of 15+ min)",
               "xgboost_leak_check": "XGBoost + swap details (size check only)"}
PLAIN = {   # readable names of the non-weather inputs
    "x_airline": "airline", "x_origin": "origin hub", "x_dest": "destination airport",
    "x_dep_hour_local": "departure hour (local)", "x_weekday": "weekday", "x_month": "month",
    "x_crs_elapsed_min": "scheduled flight time (min)", "x_distance": "distance (miles)",
    "x_days_to_holiday": "days to the nearest holiday", "x_is_holiday": "holiday",
    "x_traffic_origin_dep_1h": "origin departures in the hour",
    "x_traffic_origin_dep_3h": "origin departures within +-1 h",
    "x_traffic_dest_arr_1h": "destination arrivals in the hour",
    "x_has_prev": "valid previous leg", "x_buffer_min": "scheduled ground time (min)",
    "x_prev_status": "previous leg status at T_pred",
    "x_prev_dep_delay": "previous leg departure delay (min)",
    "x_prev_arr_delay": "previous leg arrival delay (min)",
    "x_prev_known_min_delay": "previous leg: delay known so far (min)",
    "x_chain_leg_number": "leg number in the aircraft's chain",
    "x_chain_hours": "hours since the chain started",
    "x_chain_max_known_delay": "largest known delay earlier in the chain (min)",
    "x_net_n_flights": "origin departures in the 2 h before T_pred",
    "x_net_late_share": "share of those already known late",
    "aux_prev_break_reason_sched": "broken-link reason (swap detail)",
    "aux_buffer_min_sched": "ground time of a broken link (swap detail)"}


def plain_name(feature: str) -> str:
    """'x_o_metar_gust_kt' -> 'origin METAR gust kt'; other inputs from PLAIN."""
    if feature in PLAIN:
        return PLAIN[feature]
    match = re.match(r"x_([od])_(metar|taf|radar)_(.*)", feature)
    if not match:
        return feature
    side = "origin" if match.group(1) == "o" else "destination"
    return f"{side} {match.group(2).upper()} {match.group(3).replace('_', ' ')}"


# ---- reading saved runs -------------------------------------------------------------------------

@dataclass
class Run:
    name: str
    folder: Path
    metrics: dict
    settings: dict
    inputs: dict
    _predictions: pd.DataFrame | None = field(default=None, repr=False)

    def predictions(self) -> pd.DataFrame:
        """One row per evaluation flight: ids, labels and every model's prediction."""
        if self._predictions is None:
            self._predictions = pd.read_parquet(self.folder / "predictions.parquet")
        return self._predictions

    def file(self, name: str) -> Path:
        return self.folder / name


def load_run(name: str, cfg: dict | None = None) -> Run:
    """A finished run of the training command (raises a clear error if it is missing)."""
    folder = run_dir(cfg or load_config(), name)
    if not (folder / "metrics.json").exists():
        raise FileNotFoundError(f"{folder} has no metrics.json: run the training command "
                                "first (docs/results.md lists the exact commands)")

    def read(file: str) -> dict:
        return json.loads((folder / file).read_text(encoding="utf-8"))

    return Run(name, folder, read("metrics.json"), read("settings.json"), read("inputs.json"))


def describe_runs(runs: list[Run]) -> pd.DataFrame:
    """Which data each run used (the setup cell of the notebooks)."""
    rows = []
    for run in runs:
        info, m = run.metrics["run"], run.metrics
        rows.append({"run": run.name,
                     "trained on": f"{info['train'][0]} -> {info['train'][1]}",
                     "evaluated on": f"{info['evaluate'][0]} -> {info['evaluate'][1]}",
                     "training flights": f"{m['rows']['train']:,}",
                     "evaluation flights": f"{m['rows']['evaluate']:,}",
                     "inputs": m["inputs"]["n"], "Gold version": m["gold"]["gold_sha256"]})
    return pd.DataFrame(rows).set_index("run")


# ---- notebook 04 --------------------------------------------------------------------------------

def validation_table(run: Run) -> pd.DataFrame:
    """The main table: every model on the evaluation rows (+ the next-leg models)."""
    rows = []
    for key, label in MODEL_NAMES.items():
        if key in run.metrics["models"]:
            m = run.metrics["models"][key]
            rows.append({"predicts": "this flight", "model": label, "MAE (min)": m["mae"],
                         "MAE late flights (min)": m["mae_late"], "ROC-AUC": m["roc_auc"],
                         "PR-AUC": m["pr_auc"]})
    for key, m in (run.metrics.get("next_leg") or {}).items():
        rows.append({"predicts": "next flight", "model": MODEL_NAMES[key].split(" (")[0],
                     "MAE (min)": m["mae"], "MAE late flights (min)": m["mae_late"],
                     "ROC-AUC": m["roc_auc"], "PR-AUC": None})
    table = pd.DataFrame(rows).set_index(["predicts", "model"])
    return table.round({"MAE (min)": 1, "MAE late flights (min)": 1, "ROC-AUC": 3,
                        "PR-AUC": 3})


def minutes_chart(run: Run):
    """Real vs predicted delays (minutes model) on the evaluation rows."""
    preds = run.predictions()
    real, pred = preds["y_dep_delay"], preds["pred_xgb_delay"]
    near_zero = float(np.mean(np.abs(pred) <= 10))
    real_over_60 = float(np.mean(real > 60))
    bins = np.arange(-30, 125, 5)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(real.clip(-30, 120), bins=bins, color=SPLIT_COLORS["validation"], alpha=0.6,
            label="real delay (validation flights)")
    ax.hist(pred.clip(-30, 120), bins=bins, histtype="step", color="black", linewidth=2,
            label="predicted delay (minutes model)")
    ax.set_xlabel("departure delay (minutes; below -30 and above 120 shown at the edges)")
    ax.set_ylabel("number of flights")
    ax.set_title(f"{near_zero:.0%} of the predicted delays are within 10 min of 0,\n"
                 f"while {real_over_60:.0%} of the real delays exceed 60 min", fontsize=11)
    ax.legend()
    fig.tight_layout()
    plt.close(fig)      # shown once, as the cell's result (not twice)
    return fig


def alerts_table(run: Run, cfg: dict | None = None) -> pd.DataFrame:
    """Alert rules on the evaluation rows: precision / recall / F1 and the cost per 1,000
    flights with the stated costs of config.yaml."""
    cfg = cfg or load_config()
    c_miss, c_fa = cfg["cost_missed_delay"], cfg["cost_false_alarm"]
    preds = run.predictions()
    y15 = preds["y_dep_del15"].to_numpy()
    rules = {"No alert": np.zeros(len(preds), bool),
             "Alert every flight": np.ones(len(preds), bool)}
    for key, label in (("naive_upstream", "Naive upstream (best F1)"),
                       ("xgboost", "XGBoost (best F1)")):
        score = preds["pred_naive_upstream" if key == "naive_upstream" else "pred_xgb_late15"]
        rules[label] = score >= run.metrics["models"][key]["threshold"]
    xgb = run.metrics["models"]["xgboost"]
    rules["XGBoost (lowest cost)"] = preds["pred_xgb_late15"] >= xgb["cost_threshold"]
    rows = []
    for label, alert in rules.items():
        a = metrics.at_threshold(y15, alert.astype(float), 0.5)
        rows.append({"alert rule": label, "alerts per 100 flights": 100 * a["alert_share"],
                     "precision %": 100 * a["precision"] if a["tp"] + a["fp"] else None,
                     "recall %": 100 * a["recall"], "F1": a["f1"],
                     f"cost per 1,000 flights ({c_miss:g} / {c_fa:g})":
                         metrics.alert_cost(y15, alert, c_miss, c_fa)})
    table = pd.DataFrame(rows).set_index("alert rule")
    return table.round({c: 3 if c == "F1" else 1 for c in table.columns})


def reliability_chart(run: Run):
    """Predicted chance vs observed share of late flights, per bin of 0.1 (calibration)."""
    table = pd.DataFrame(run.metrics["reliability"]["xgboost"])
    ece = run.metrics["models"]["xgboost"]["ece"]
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color="grey", linestyle="--", label="perfect calibration")
    ax.plot(table["predicted"], table["observed"], marker="o",
            color=SPLIT_COLORS["validation"], label="XGBoost (validation flights)")
    ax.set_xlabel("predicted chance of a 15+ min delay")
    ax.set_ylabel("share of those flights really 15+ min late")
    ax.set_title(f"Predicted chances are close to reality (ECE = {ece:.3f})"
                 if ece < 0.05 else f"Predicted chances are off (ECE = {ece:.3f})")
    ax.legend()
    fig.tight_layout()
    plt.close(fig)      # shown once, as the cell's result (not twice)
    return fig


def weaker_table(run: Run) -> pd.DataFrame:
    """XGBoost on subsets of the evaluation rows: months, event days, storm days, hubs."""
    groups = pd.DataFrame(run.metrics["groups"]["xgboost"])
    hubs = groups[groups["grouping"] == "hub"].sort_values("roc_auc")
    labels = {"winter_storm_2026_01": "winter storm days (2026-01-24 -> 27)",
              "without event days": "without the winter storm days",
              "storm day": "thunderstorm day at the origin", "clear day": "no thunderstorm"}
    picked = [groups[groups["grouping"] == "all"],
              groups[groups["grouping"] == "month"],
              groups[groups["group"].isin(["without event days", "winter_storm_2026_01"])],
              groups[groups["grouping"] == "origin_weather"],
              hubs.head(1).assign(group=lambda d: "weakest hub: " + d["group"]),
              hubs.tail(1).assign(group=lambda d: "strongest hub: " + d["group"])]
    table = pd.concat(picked)
    table["flights"] = table["rows"].map("{:,}".format)
    table["late %"] = 100 * table["late_share"]
    table["group"] = table["group"].replace(labels)
    table = table.rename(columns={"group": "flights in", "mae": "MAE (min)",
                                  "roc_auc": "ROC-AUC"})
    out = table.set_index("flights in")[["flights", "late %", "MAE (min)", "ROC-AUC"]]
    return out.round({"late %": 1, "MAE (min)": 1, "ROC-AUC": 3})


def importance_table(run: Run, top: int = 10) -> pd.DataFrame:
    """The inputs whose shuffling hurts the chance model most on validation, with their
    rank by gain importance next to it."""
    table = pd.read_csv(run.file("importance.csv"))
    table["rank by gain"] = table["gain_late15"].rank(ascending=False, method="min")
    table = table.sort_values("auc_drop", ascending=False).head(top)
    out = pd.DataFrame({"input": table["feature"], "meaning": table["feature"].map(plain_name),
                        "ROC-AUC drop when shuffled": table["auc_drop"].round(3),
                        "rank by gain": table["rank by gain"].astype(int)})
    out.index = pd.RangeIndex(1, len(out) + 1, name="rank")
    return out


def search_table(run: Run) -> pd.DataFrame:
    """The 6 settings tried on the training sample, scored on validation (both tasks)."""
    search = pd.read_csv(run.file("search.csv"))
    wide = search.pivot_table(index=["setting", "x_dest", "max_depth"], columns="task",
                              values=["score", "n_trees"]).reset_index()
    wide.columns = [" ".join(map(str, c)).strip() for c in wide.columns]
    chosen = run.metrics["chosen"]
    names = {"late15": "chance model", "delay": "minutes model"}
    out = pd.DataFrame({
        "setting": wide["setting"], "x_dest": wide["x_dest"],
        "tree depth": wide["max_depth"].astype(int),
        "ROC-AUC (chance model)": wide["score late15"].round(3),
        "MAE (min, minutes model)": wide["score delay"].round(2),
        "chosen for": [", ".join(names[t] for t in names if chosen[t] == s)
                       for s in wide["setting"]]}).set_index("setting")
    return out.loc[[s["name"] for s in SEARCH]]          # the order of the search


def backtest_table(with_weather: Run, without_weather: Run) -> pd.DataFrame:
    """Summer backtest: XGBoost with and without the weather inputs, overall / storm / clear."""
    groups = {label: pd.DataFrame(run.metrics["groups"]["xgboost"]).set_index("group")
              for label, run in (("with weather inputs", with_weather),
                                 ("without weather inputs", without_weather))}
    rows = []
    for part, key in (("all flights", "all"), ("thunderstorm days at the origin", "storm day"),
                      ("days without thunderstorm", "clear day")):
        for label, table in groups.items():
            rows.append({"flights in": part, "model": label,
                         "flights": f"{int(table.loc[key, 'rows']):,}",
                         "ROC-AUC": table.loc[key, "roc_auc"],
                         "MAE (min)": table.loc[key, "mae"]})
    out = pd.DataFrame(rows).set_index(["flights in", "model"])
    return out.round({"ROC-AUC": 3, "MAE (min)": 1})


# ---- notebook 04b: 1 year vs 2 years ------------------------------------------------------------

class RuleMissing(RuntimeError):
    """A decision rule (e.g. 1-year vs 2-year) is not written in the learning log."""


def decision_rule(path: Path = LEARNING_LOG, topic: str = RULE_TOPIC) -> str:
    """The learning-log entry whose heading names `topic` (heading + text, up to the next
    heading). A heading = '##' after at most 3 spaces (Markdown). Raises RuleMissing when there
    is none: the rule must be written BEFORE any result is looked at."""
    text = path.read_text(encoding="utf-8") if path.exists() else ""
    pattern = rf"^ {{0,3}}##[^\n]*{re.escape(topic)}[^\n]*\n.*?(?=^ {{0,3}}##\s|\Z)"
    match = re.search(pattern, text, flags=re.MULTILINE | re.DOTALL | re.IGNORECASE)
    if not match or "rule" not in match.group(0).lower():
        example = (" (for example: '2 years wins only if the 95 % day-block bootstrap interval "
                   "of MAE(2y) - MAE(1y) is entirely below 0; otherwise keep 2025 only')"
                   if topic == RULE_TOPIC else "")
        raise RuleMissing(
            f"No decision rule for the {topic} experiment in docs/learning_log.md. "
            f"Write it there BEFORE looking at any result{example}, with a "
            f"'## ...{topic}...' heading, then run this again.")
    return match.group(0).strip()


def period_runs_table(one_year: Run, two_years: Run) -> pd.DataFrame:
    """How the two runs were trained: same function, same settings, same validation."""
    rows = []
    for label, run in (("1 year (2025)", one_year), ("2 years (2024 + 2025)", two_years)):
        m, full = run.metrics, run.metrics["full_runs"]
        rows.append({"training data": label,
                     "months": f"{m['run']['train'][0]} -> {m['run']['train'][1]}",
                     "training flights": f"{m['rows']['train']:,}",
                     "late % (training)": round(100 * m["rows"]["train_late_share"], 1),
                     "trees (minutes / chance)": f"{full['delay']['n_trees']} / "
                                                 f"{full['late15']['n_trees']}",
                     "settings": f"{run.settings['chosen']['delay']['name']} / "
                                 f"{run.settings['chosen']['late15']['name']}",
                     "training time (s)": round(full["delay"]["train_seconds"]
                                                + full["late15"]["train_seconds"])})
    return pd.DataFrame(rows).set_index("training data")


def compare_runs(base: Run, other: Run, labels: tuple[str, str], n_boot: int = N_BOOT,
                 seed: int = metrics.SEED) -> dict:
    """Validation scores of two runs that differ only by their data (same inputs, same XGBoost
    settings: checked) on the SAME flights (checked), and the day-block bootstrap of the
    differences other - base: MAE of the minutes model, ROC-AUC of the chance model.
    labels = (name of base, name of other), used as keys of 'mae' / 'roc_auc'."""
    for task in ("delay", "late15"):
        same_inputs = (base.inputs["features_per_model"][task]
                       == other.inputs["features_per_model"][task])
        same_params = (base.settings["chosen"][task]["params"]
                       == other.settings["chosen"][task]["params"])
        if not (same_inputs and same_params):
            raise ValueError(f"the two runs differ by more than their data ({task}): "
                             "same inputs and settings are required")
    a = base.predictions().set_index("id_flight_key")
    b = other.predictions().set_index("id_flight_key")
    if len(a) != len(b) or not a.index.sort_values().equals(b.index.sort_values()):
        raise ValueError("the two runs were not scored on the same validation flights")
    b = b.loc[a.index]                                   # same flights, same order
    y, y15, days = b["y_dep_delay"].to_numpy(), b["y_dep_del15"].to_numpy(), b["id_date"]
    codes, n_days = metrics.day_codes(days)
    mae_1 = metrics.DayBlockMean(np.abs(y - a["pred_xgb_delay"].to_numpy()), codes, n_days)
    mae_2 = metrics.DayBlockMean(np.abs(y - b["pred_xgb_delay"].to_numpy()), codes, n_days)
    auc_1 = metrics.DayBlockAUC(y15, a["pred_xgb_late15"].to_numpy(), codes, n_days)
    auc_2 = metrics.DayBlockAUC(y15, b["pred_xgb_late15"].to_numpy(), codes, n_days)
    every_day_once = np.ones(n_days)

    def differences(drawn):
        return mae_2(drawn) - mae_1(drawn), auc_2(drawn) - auc_1(drawn)

    boot = metrics.day_block_bootstrap(days, differences, n_boot=n_boot, seed=seed)
    mae_diff, auc_diff = differences(every_day_once)
    first, second = labels
    return {"flights": len(y), "days": n_days, "n_boot": n_boot, "seed": seed,
            "mae": {first: mae_1(every_day_once), second: mae_2(every_day_once)},
            "roc_auc": {first: auc_1(every_day_once), second: auc_2(every_day_once)},
            "mae_diff": mae_diff, "mae_interval": metrics.interval(boot[:, 0]),
            "auc_diff": auc_diff, "auc_interval": metrics.interval(boot[:, 1])}


def compare_periods(one_year: Run, two_years: Run, n_boot: int = N_BOOT,
                    seed: int = metrics.SEED) -> dict:
    """compare_runs for notebook 04b: differences 2 years - 1 year."""
    return compare_runs(one_year, two_years, ("1 year", "2 years"), n_boot, seed)


def period_scores_table(comparison: dict) -> pd.DataFrame:
    c = comparison
    table = pd.DataFrame({
        "MAE (min)": [c["mae"]["1 year"], c["mae"]["2 years"], c["mae_diff"]],
        "ROC-AUC": [c["roc_auc"]["1 year"], c["roc_auc"]["2 years"], c["auc_diff"]]},
        index=pd.Index(["1 year (2025)", "2 years (2024 + 2025)", "difference (2 y - 1 y)"],
                       name="validation, XGBoost"))
    return table.round({"MAE (min)": 2, "ROC-AUC": 4})


def period_chart(comparison: dict):
    """The two differences (2 years - 1 year) with their 95 % day-block intervals."""
    c = comparison
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    panels = ((axes[0], "mae", "MAE difference (minutes)", "below 0", 3),
              (axes[1], "auc", "ROC-AUC difference", "above 0", 4))
    for ax, key, label, better, decimals in panels:
        low, high = c[f"{key}_interval"]
        value = c[f"{key}_diff"]
        ax.bar([0], [value], color=SPLIT_COLORS["validation"], width=0.5)
        ax.errorbar([0], [value], yerr=[[value - low], [high - value]], color="black",
                    capsize=8, linewidth=2)
        ax.axhline(0, color="grey", linewidth=1)
        ax.set_xticks([0], ["2 years - 1 year"])
        ax.set_ylabel(label)
        ax.set_title(f"{value:+.{decimals}f}, 95 % interval [{low:+.{decimals}f}, "
                     f"{high:+.{decimals}f}]\n(2 years better if {better})", fontsize=10)
    mae_low, mae_high = c["mae_interval"]
    verdict = ("2 years is better on MAE, beyond day-to-day luck" if mae_high < 0 else
               "2 years is worse on MAE, beyond day-to-day luck" if mae_low > 0 else
               "the MAE difference is within day-to-day luck")
    fig.suptitle(f"Validation, {c['days']} days resampled {c['n_boot']:,} times: {verdict}")
    fig.tight_layout()
    plt.close(fig)      # shown once, as the cell's result (not twice)
    return fig


def rule_lines(comparison: dict, rule_text: str, labels: tuple[str, str], if_below: str,
               otherwise: str) -> str:
    """The 3-line conclusion of a 'MAE(other) - MAE(base) interval entirely below 0' rule
    applied to a compare_runs result. labels = (base, other) as written in the lines;
    if_below / otherwise = the decision in each case. Stops if the logged rule names another
    metric or another condition (the text and the code must say the same thing)."""
    words = rule_text.lower()
    if "mae" not in words or "below 0" not in words:
        raise ValueError("the rule in docs/learning_log.md is not 'MAE difference interval "
                         "entirely below 0': update the code to the written rule first")
    base, other = labels
    c = comparison
    low, high = c["mae_interval"]
    a_low, a_high = c["auc_interval"]
    return "\n".join([
        f"1. MAE({other}) - MAE({base}) = {c['mae_diff']:+.2f} min, 95 % interval "
        f"[{low:+.2f}, {high:+.2f}] ({c['days']} validation days resampled {c['n_boot']:,} "
        "times).",
        f"2. ROC-AUC({other}) - ROC-AUC({base}) = {c['auc_diff']:+.4f}, 95 % interval "
        f"[{a_low:+.4f}, {a_high:+.4f}] (reported, not part of the rule).",
        "3. Rule: the MAE interval is " + (f"entirely below 0 -> {if_below}" if high < 0 else
                                           f"not entirely below 0 -> {otherwise}"),
    ])


def apply_rule(comparison: dict, rule_text: str) -> str:
    """The 3-line conclusion of notebook 04b: keep 2024 + 2025 only if the 95 % interval of
    MAE(2y) - MAE(1y) is entirely below 0; otherwise train on 2025 only."""
    return rule_lines(comparison, rule_text, ("1 year", "2 years"),
                      "keep 2024 + 2025 for training.", "train on 2025 only.")
