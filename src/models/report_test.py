"""Tables and charts of notebook 06 §4: the frozen models on the test months (Phase 4 part 3).

Read from <results_dir>/<run>/test/ (python -m src.models.test_scoring score), the one-time
marker, the validation re-score and the test-input log. Nothing here trains, scores or chooses
a model. The definitions are the ones written before the test months were opened: day-block
intervals (whole days resampled 1,000 times, seed 2026), the seed spread of a difference = the
larger of the two models' MAE ranges over seeds 2026-2028, "meaningful" = the interval excludes
0 AND the difference is larger than the seed spread. The alert thresholds are the ones frozen on
validation.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingest.utils import load_config
from src.models import (
    ablation,
    metrics,
    production,
    report_phase3,
    report_phase4,
    test_inputs,
    test_scoring,
    xgb_embeddings,
)
from src.models.fusion import DECISION_SEED, FusionSpec
from src.models.report_phase3 import N_BOOT, compare_two, load_unimodal
from src.models.report_phase4 import ARCH_LABELS, config_run, is_meaningful
from src.models.tracking import results_dir, run_dir

TEST = test_scoring.TEST_SUBDIR
PHASE3_LABELS = {run: label for label, run in report_phase3.UNIMODAL_RUNS.items()} | {
    "p3_rotation_gru": "Rotation GRU (earlier legs)",
    "p3_rotation_numbers": "Rotation reference: rotation numbers"}
FULL = FusionSpec()
FUSION_LABEL = "Fusion (cross-attention, seed 2026)"
AVERAGE_LABEL = "Average of XGBoost and the fusion"
PRODUCTION_ROWS = (("XGBoost (Phase 2)", "xgboost"), (FUSION_LABEL, production.FUSION_RUN),
                   ("XGBoost + compressed embeddings", xgb_embeddings.RUN),
                   (AVERAGE_LABEL, production.AVERAGE_RUN))
# the plan's ablation rows (docs/project_plan.md §10 step 4.3) + the whole-source removals
PLAN_SPECS = (FULL, FusionSpec(("tabular", "rotation", "radar")),
              FusionSpec(drop_sources=("text",)),
              FusionSpec(("tabular", "rotation", "text")),
              FusionSpec(drop_sources=("radar",)), FusionSpec(no_destination=True),
              FusionSpec(("tabular", "text", "radar")), FusionSpec(("tabular",)),
              FusionSpec(drop_sources=("text", "radar")))
CONCLUSION_SPECS = (FusionSpec(("tabular", "text", "radar")), FusionSpec(("tabular",)),
                    FusionSpec(("tabular", "rotation")),
                    FusionSpec(("tabular", "rotation", "radar")),
                    FusionSpec(drop_sources=("text",)), FusionSpec(("tabular", "rotation", "text")),
                    FusionSpec(drop_sources=("radar",)), FusionSpec(drop_sources=("text", "radar")),
                    FusionSpec(no_destination=True))
COLORS = {"xgboost": "#8c8c8c", production.FUSION_RUN: "#f47230",
          production.AVERAGE_RUN: "#257de0"}
_CACHE: dict = {}


# ---- reading ------------------------------------------------------------------------------------

def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def marker(cfg: dict | None = None) -> dict:
    return _json(results_dir(cfg or load_config()) / test_scoring.MARKER_FILE)


def test_metrics(cfg: dict, run: str) -> dict:
    return _json(run_dir(cfg, run) / TEST / "metrics.json")


def test_frame(cfg: dict, model: str) -> pd.DataFrame:
    """The test predictions of one model in the standard frame (production.model_frame)."""
    key = ("frame", model)
    if key not in _CACHE:
        _CACHE[key] = production.model_frame(cfg, model, subdir=TEST)
    return _CACHE[key]


def entry_label(e: dict) -> str:
    if e["family"] == "phase2":
        return report_phase4.report_model_label(e["model"])
    if e["model"] == "xgboost_embeddings":
        return "XGBoost + compressed embeddings"
    if e["model"] == "average":
        return AVERAGE_LABEL
    if e["family"] == "phase3":
        return PHASE3_LABELS.get(e["run"], e["run"])
    s = e["settings"]
    return f"{ARCH_LABELS[s['arch']]}: {e['label']}, seed {s['seed']}"


def scores(cfg: dict | None = None) -> pd.DataFrame:
    """One row per frozen model: its test scores at the frozen thresholds."""
    cfg = cfg or load_config()
    if "scores" in _CACHE:
        return _CACHE["scores"]
    rows, saved = [], {}
    for e in production.read_freeze(cfg)["models"]:
        m = saved.setdefault(e["run"], test_metrics(cfg, e["run"]))
        phase2 = e["run"] == production.XGB_RUN
        s = m["models"][e["model"]] if phase2 else m["model"]
        nl = m["next_leg"][e["model"]] if phase2 else m["next_leg"]
        rows.append({"run": e["run"], "model": e["model"], "family": e["family"],
                     "label": entry_label(e), "production": e["production"],
                     "config": e.get("label") if e["family"] == "phase4_fusion" else None,
                     "arch": e["settings"].get("arch"), "seed": e["settings"].get("seed"),
                     "MAE (min)": s["mae"], "storm-day MAE": s["mae_storm"],
                     "ROC-AUC": s["roc_auc"], "ECE": s.get("ece"),
                     "threshold": s["threshold"], "precision": s["precision"],
                     "recall": s["recall"], "F1": s["f1"], "cost threshold": s["cost_threshold"],
                     "cost / 1,000": s["cost_per_1000"],
                     "next-leg MAE": nl["mae"] if nl else np.nan,
                     "validation MAE": production.scores_of(
                         cfg, e["run"], e["model"] if phase2 else None)["mae"]})
    _CACHE["scores"] = pd.DataFrame(rows)
    return _CACHE["scores"]


def _row(cfg: dict, run: str, model: str) -> pd.Series:
    table = scores(cfg)
    return table[(table["run"] == run) & (table["model"] == model)].iloc[0]


def _format(table: pd.DataFrame, decimals: dict) -> pd.DataFrame:
    out = table.astype(float).round(decimals)
    return out.astype(object).where(out.notna(), "–")


# ---- were the test months opened once, with the frozen models? ----------------------------------

def opening_table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    m, r = marker(cfg), _json(results_dir(cfg) / test_scoring.RESCORE_FILE)
    facts = _json(results_dir(cfg) / test_scoring.WINDOW_FILE)
    rows = [("Freeze written", m["freeze_created"]),
            ("Test months opened (marker)", m["opened"]),
            ("Freeze SHA-256 (first 16)", m["freeze_sha256"][:16]),
            ("Test months", f"{m['test_months'][0]} -> {m['test_months'][-1]} "
                            f"({facts['days']} days, {facts['rows']:,} flights)"),
            ("Models scored", f"{m['models']} (every frozen model)"),
            ("Validation re-score before opening",
             f"{r['identical_models']} of {r['models_rescored']} models identical; networks "
             f"within {r['network_max_diff_minutes']:.1e} min / "
             f"{r['network_max_diff_prob']:.1e} in chance"),
            ("Production model", AVERAGE_LABEL)]
    return pd.DataFrame(rows, columns=["item", "value"]).set_index("item")


RULES = "Rules (constant, naive)"
RESCORE_GROUPS = {"constant": RULES, "naive_upstream": RULES, "naive_buffer": RULES,
                  "xgboost": "XGBoost models", "xgboost_embeddings": "XGBoost models",
                  "unimodal": "Phase 3 networks", "fusion": "Fusion networks",
                  "average": "Average (production)"}


def rescore_table(cfg: dict | None = None) -> pd.DataFrame:
    """The validation re-score: per family, how many models came back identical and the
    largest differences (prediction and saved validation scores)."""
    cfg = cfg or load_config()
    records = pd.DataFrame(_json(results_dir(cfg) / test_scoring.RESCORE_FILE)["models"])
    records["family"] = records["model"].map(RESCORE_GROUPS)
    records["identical"] = (records["max_diff_minutes"] == 0) & (records["max_diff_prob"] == 0)
    out = records.groupby("family", sort=False).agg(
        models=("run", "size"), identical=("identical", "sum"),
        **{"max diff (min)": ("max_diff_minutes", "max"),
           "max diff (chance)": ("max_diff_prob", "max"),
           "max score diff": ("metrics_max_diff", "max"), "passed": ("passed", "all")})
    out.index.name = "validation re-score"
    for col in ("max diff (min)", "max diff (chance)", "max score diff"):
        out[col] = out[col].map(lambda v: "0" if v == 0 else f"{v:.1e}")
    return out


def inputs_table(cfg: dict | None = None) -> pd.DataFrame:
    """Per test month: flights and the share with each input present (the rest is missing and
    encoded like any missing source)."""
    cfg = cfg or load_config()
    rows = {}
    for r in test_inputs.read_log(cfg)["match_rates"]:
        rows[r["month"]] = {
            "flights": f"{r['flights']:,}",
            "METAR o / d (%)": f"{100 * r['o_metar']:.1f} / {100 * r['d_metar']:.1f}",
            "TAF o / d (%)": f"{100 * r['o_taf']:.1f} / {100 * r['d_taf']:.1f}",
            "radar o / d (%)": f"{100 * r['o_radar']:.1f} / {100 * r['d_radar']:.1f}",
            "earlier legs (%)": f"{100 * r['rotation']:.1f}",
            "radar-gap flights": r["radar_gap_flights"]}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "test month"
    return out


def unseen_table(cfg: dict | None = None) -> pd.DataFrame:
    """Category levels never seen in training (missing for XGBoost, the unseen code for the
    networks) and the test flights that have one."""
    cfg = cfg or load_config()
    facts = _json(results_dir(cfg) / test_scoring.WINDOW_FILE)
    rows = {c: {"levels": ", ".join(v), "test flights": facts["flights_with_unseen_level"][c]}
            for c, v in facts["unseen_levels"].items()}
    if "rotation_unseen_airport_legs" in facts:
        rows["rotation legs (airports)"] = {
            "levels": "airport of an earlier leg not seen in training",
            "test flights": f"{facts['rotation_unseen_airport_legs']:,} of "
                            f"{facts['rotation_legs']:,} legs"}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "input"
    return out


# ---- how does every model score? ----------------------------------------------------------------

def _plan_rows(cfg: dict) -> dict:
    rows = {"Naive upstream (rule)": (production.XGB_RUN, "naive_upstream"),
            "XGBoost (Phase 2)": (production.XGB_RUN, "xgboost")}
    for spec in PLAN_SPECS:
        rows[f"Fusion: {ablation.config_label(spec)}"] = (config_run(spec), "fusion")
    rows[f"{AVERAGE_LABEL} (production)"] = (production.AVERAGE_RUN, "average")
    return {label: _row(cfg, *key) for label, key in rows.items()}


def accuracy_table(cfg: dict | None = None) -> pd.DataFrame:
    """The plan's ablation table on the test months (fusion: seed 2026), delay and ranking."""
    cfg = cfg or load_config()
    rows = pd.DataFrame(_plan_rows(cfg)).T
    out = _format(rows[["MAE (min)", "storm-day MAE", "ROC-AUC", "ECE", "next-leg MAE"]],
                  {"MAE (min)": 3, "storm-day MAE": 2, "ROC-AUC": 4, "ECE": 4,
                   "next-leg MAE": 3})
    out.index.name = "test months"
    return out


def alerts_table(cfg: dict | None = None) -> pd.DataFrame:
    """The alerts at the frozen thresholds: precision, recall and F1 at the best-F1 threshold,
    the cost per 1,000 flights at the cheapest-cost threshold (both chosen on validation)."""
    cfg = cfg or load_config()
    rows = pd.DataFrame(_plan_rows(cfg)).T
    out = _format(rows[["threshold", "precision", "recall", "F1", "cost / 1,000"]],
                  {"threshold": 3, "precision": 3, "recall": 3, "F1": 3, "cost / 1,000": 1})
    out.index.name = "test months, frozen thresholds"
    return out


def all_models_table(cfg: dict | None = None) -> pd.DataFrame:
    """Every frozen model on the test months (fusion runs: every seed)."""
    cfg = cfg or load_config()
    t = scores(cfg).set_index("label")
    out = _format(t[["MAE (min)", "validation MAE", "ROC-AUC", "F1", "cost / 1,000",
                     "next-leg MAE"]],
                  {"MAE (min)": 3, "validation MAE": 3, "ROC-AUC": 4, "F1": 3,
                   "cost / 1,000": 1, "next-leg MAE": 3})
    out.columns = ["test MAE", "validation MAE", "ROC-AUC", "F1", "cost / 1,000",
                   "next-leg MAE"]
    out.index.name = "frozen model (test months)"
    return out


# ---- differences with day-block intervals -------------------------------------------------------

class SortedDayBlockAUC(metrics.DayBlockAUC):
    """metrics.DayBlockAUC with the same pairs matrix built about 4 times faster: the late
    flights' scores are sorted once (the binary search then walks forward) and the on-time
    flights are grouped by day once. Every pair count is a multiple of 0.5 far below 2^52, so
    the sums are exact in any order: the matrix is identical (tested)."""

    def __init__(self, y, score, codes, n_days: int):
        y, score = np.asarray(y), np.asarray(score, dtype="float64")
        codes = np.asarray(codes)
        late = y == 1
        order = np.argsort(score[late], kind="mergesort")
        late_score, late_day = score[late][order], codes[late][order]
        on_score, on_day = score[~late], codes[~late]
        by_day = np.argsort(on_day, kind="stable")
        bounds = np.searchsorted(on_day[by_day], np.arange(n_days + 1))
        self.pairs = np.zeros((n_days, n_days))
        for day in range(n_days):
            on_time = np.sort(on_score[by_day[bounds[day]:bounds[day + 1]]])
            below = np.searchsorted(on_time, late_score, side="left")
            ties = np.searchsorted(on_time, late_score, side="right") - below
            self.pairs[:, day] = np.bincount(late_day, weights=below + 0.5 * ties,
                                             minlength=n_days)
        self.late = np.bincount(codes[late], minlength=n_days).astype("float64")
        self.on_time = np.bincount(on_day, minlength=n_days).astype("float64")


def block_parts(base: pd.DataFrame, frame: pd.DataFrame) -> dict:
    """The day-block pieces of one model on the flights of `base` (frame aligned to base):
    MAE, ROC-AUC and next-leg MAE as functions of the day weights."""
    y, y15 = base["y_dep_delay"].to_numpy(), base["y_dep_del15"].to_numpy()
    codes, n_days = metrics.day_codes(base["id_date"])
    ok = (base["next_label_ok"].astype(bool).to_numpy()
          & frame["pred_next_delay"].notna().to_numpy())
    yn = base["y_next_dep_delay"].to_numpy()[ok]
    return {"days": base["id_date"], "n_days": n_days, "flights": len(y), "next_rows": ok,
            "mae": metrics.DayBlockMean(np.abs(y - frame["pred_delay"].to_numpy()), codes,
                                        n_days),
            "auc": SortedDayBlockAUC(y15, frame["pred_late15"].to_numpy(), codes, n_days),
            "next": metrics.DayBlockMean(np.abs(yn - frame["pred_next_delay"].to_numpy()[ok]),
                                         codes[ok], n_days) if ok.any() else None}


def compare_parts(a: dict, b: dict, n_boot: int = N_BOOT) -> dict:
    """Day-block bootstrap of b - a (same flights, same days): MAE, ROC-AUC and, when both
    predict the next leg on the same flights, the next-leg MAE."""
    nxt = (a["next"] is not None and b["next"] is not None
           and np.array_equal(a["next_rows"], b["next_rows"]))

    def diff(drawn):
        out = [b["mae"](drawn) - a["mae"](drawn), b["auc"](drawn) - a["auc"](drawn)]
        return out + [b["next"](drawn) - a["next"](drawn) if nxt else np.nan]

    boot = metrics.day_block_bootstrap(a["days"], diff, n_boot=n_boot)
    full = diff(np.ones(a["n_days"]))
    return {"flights": a["flights"], "days": a["n_days"], "mae_diff": full[0],
            "mae_interval": metrics.interval(boot[:, 0]), "auc_diff": full[1],
            "auc_interval": metrics.interval(boot[:, 1]), "next_diff": full[2],
            "next_interval": metrics.interval(boot[:, 2]) if nxt else (np.nan, np.nan)}


def compare3(base: pd.DataFrame, other: pd.DataFrame, n_boot: int = N_BOOT,
             flights=None) -> dict:
    """Day-block bootstrap of other - base on the same flights: MAE, ROC-AUC and (when both
    predict it) the next-leg MAE on the next_label_ok flights."""
    other = production.aligned(base, other)
    if flights is not None:
        keep = base["id_flight_key"].isin(pd.Index(flights)).to_numpy()
        base, other = base[keep].reset_index(drop=True), other[keep].reset_index(drop=True)
    return compare_parts(block_parts(base, base), block_parts(base, other), n_boot)


def test_parts(cfg: dict, model: str, storm: bool = False) -> dict:
    """block_parts of one model's test predictions, on every test flight or the storm-day ones
    (one canonical flight order: XGBoost's; cached)."""
    key = ("parts", model, storm)
    if key not in _CACHE:
        base = test_frame(cfg, "xgboost")
        frame = production.aligned(base, test_frame(cfg, model))
        if storm:
            keep = base["aux_origin_storm_day"].astype(bool).to_numpy()
            base = base[keep].reset_index(drop=True)
            frame = frame[keep].reset_index(drop=True)
        _CACHE[key] = block_parts(base, frame)
    return _CACHE[key]


def test_compare(cfg: dict, base: str, other: str, storm: bool = False) -> dict:
    """Day-block bootstrap of other - base on the test months (or their storm days)."""
    key = ("compare", base, other, storm)
    if key not in _CACHE:
        _CACHE[key] = compare_parts(test_parts(cfg, base, storm), test_parts(cfg, other, storm))
    return _CACHE[key]


def fmt(diff: float, interval, digits: int = 3) -> str:
    if diff is None or not np.isfinite(diff):
        return "–"
    return f"{diff:+.{digits}f} [{interval[0]:+.{digits}f}, {interval[1]:+.{digits}f}]"


# ---- does the production model beat XGBoost and the fusion? -------------------------------------

def production_table(cfg: dict | None = None) -> pd.DataFrame:
    cfg = cfg or load_config()
    rows = {label: _row(cfg, production.XGB_RUN if run == "xgboost" else run,
                        "xgboost" if run == "xgboost" else
                        "xgboost_embeddings" if run == xgb_embeddings.RUN else
                        "average" if run == production.AVERAGE_RUN else "fusion")
            for label, run in PRODUCTION_ROWS}
    out = _format(pd.DataFrame(rows).T[["MAE (min)", "ROC-AUC", "next-leg MAE", "storm-day MAE",
                                        "ECE", "cost / 1,000"]],
                  {"MAE (min)": 3, "ROC-AUC": 4, "next-leg MAE": 3, "storm-day MAE": 2,
                   "ECE": 4, "cost / 1,000": 1})
    out.index.name = "test months"
    return out


PRODUCTION_PAIRS = (("Average - XGBoost", "xgboost", production.AVERAGE_RUN),
                    ("Average - fusion", production.FUSION_RUN, production.AVERAGE_RUN),
                    ("Fusion - XGBoost", "xgboost", production.FUSION_RUN),
                    ("XGBoost + embeddings - XGBoost", "xgboost", xgb_embeddings.RUN))


def production_differences(cfg: dict | None = None) -> pd.DataFrame:
    """The production model against XGBoost and against the fusion on the test months
    (reported, not a decision): difference [95 % day-block interval]."""
    cfg = cfg or load_config()
    rows = {}
    for label, base, other in PRODUCTION_PAIRS:
        c = test_compare(cfg, base, other)
        rows[label] = {"MAE (min)": fmt(c["mae_diff"], c["mae_interval"]),
                       "ROC-AUC": fmt(c["auc_diff"], c["auc_interval"], 4),
                       "next-leg MAE (min)": fmt(c["next_diff"], c["next_interval"])}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = f"test months ({c['days']} days resampled)"
    return out


# ---- which modalities matter in summer? ---------------------------------------------------------

def config_seed_values(cfg: dict | None = None) -> dict:
    """{configuration label: DataFrame (seed, MAE, ROC-AUC, next-leg MAE)} on the test months."""
    t = scores(cfg or load_config())
    fusion_rows = t[t["family"].eq("phase4_fusion") & t["arch"].eq(ablation.ARCH)]
    return {label: part.rename(columns={"MAE (min)": "MAE"})[["seed", "MAE", "ROC-AUC",
                                                               "next-leg MAE"]]
            for label, part in fusion_rows.groupby("config", sort=False)}


def config_spreads(cfg: dict | None = None) -> dict:
    """{label: seed spread of its difference to the full fusion} on the test months = the larger
    of the two models' MAE ranges over the three seeds (the written definition)."""
    values = config_seed_values(cfg or load_config())
    full = values[ablation.config_label(FULL)]
    full_range = full["MAE"].max() - full["MAE"].min()
    return {label: max(full_range, v["MAE"].max() - v["MAE"].min()) for label, v in
            values.items()}


def config_seed_table(cfg: dict | None = None) -> pd.DataFrame:
    """Per configuration over the three seeds: test MAE mean and range, ROC-AUC and next-leg
    means, and the validation MAE mean for comparison."""
    cfg = cfg or load_config()
    validation = report_phase4.seed_values(cfg)
    rows = {}
    for label, v in config_seed_values(cfg).items():
        rows[label] = {"test MAE mean": v["MAE"].mean(),
                       "test MAE range": v["MAE"].max() - v["MAE"].min(),
                       "test ROC-AUC mean": v["ROC-AUC"].mean(),
                       "test next-leg mean": v["next-leg MAE"].mean(),
                       "validation MAE mean": validation[label]["MAE"].mean()}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "fusion configuration"
    return out.round({"test MAE mean": 3, "test MAE range": 3, "test ROC-AUC mean": 4,
                      "test next-leg mean": 3, "validation MAE mean": 3})


def config_comparisons(cfg: dict | None = None, seed: int = DECISION_SEED) -> dict:
    """{label: compare3(full fusion, configuration)} on the test months, one seed."""
    cfg = cfg or load_config()
    full = config_run(FULL, seed)
    return {ablation.config_label(s): test_compare(cfg, full, config_run(s, seed))
            for s in ablation.CONFIGS if s != FULL}


def config_differences(comparisons: dict, spreads: dict) -> pd.DataFrame:
    out = report_phase4.differences_table(comparisons, spreads)
    out.index.name = "minus the full fusion (test)"
    return out


def ablation_chart(comparisons: dict, spreads: dict):
    return report_phase4.ablation_chart(
        comparisons, spreads, keep=report_phase4.with_tabular(),
        title=f"Test months, seed {DECISION_SEED}: minus the full fusion "
              "(95 % day-block interval)")


# ---- which validation conclusions hold in summer? -----------------------------------------------

def call(c: dict, spread: float | None = None) -> str:
    """The reading of one difference: 'lower MAE' / 'higher MAE' when its interval excludes 0
    (and, for an ablation, it is larger than the seed spread), else 'within noise'."""
    low, high = c["mae_interval"]
    if spread is not None and not is_meaningful(c, spread):
        return "within noise"
    return "lower MAE" if high < 0 else "higher MAE" if low > 0 else "within noise"


def conclusions_table(cfg: dict | None = None) -> pd.DataFrame:
    """Each key difference on validation and on the test months, its reading on both, and
    whether the conclusion holds. Architecture and production rows: interval only (their rule);
    ablation rows: interval and seed spread (the written definition)."""
    cfg = cfg or load_config()
    rows = []
    arch_val = report_phase4.architecture_comparisons(cfg)
    for arch in report_phase4.CHALLENGERS:
        test = test_compare(cfg, report_phase4.arch_run("late", DECISION_SEED),
                            report_phase4.arch_run(arch, DECISION_SEED))
        rows.append((f"{ARCH_LABELS[arch]} - late fusion", arch_val[arch], None, test, None))
    prod_val = report_phase4.production_comparisons(cfg)
    for label, base, other in PRODUCTION_PAIRS:
        if base == "xgboost":
            val = prod_val[other]
        else:
            val = report_phase4.compare_frames(production.model_frame(cfg, base),
                                               production.model_frame(cfg, other))
        rows.append((label, val, None, test_compare(cfg, base, other), None))
    val_cfg, val_spreads = (report_phase4.ablation_comparisons(cfg),
                            report_phase4.difference_spreads(cfg))
    test_cfg, test_spreads = config_comparisons(cfg), config_spreads(cfg)
    for spec in CONCLUSION_SPECS:
        label = ablation.config_label(spec)
        rows.append((f"{label} - all modalities", val_cfg[label], val_spreads[label],
                     test_cfg[label], test_spreads[label]))
    out = {}
    for label, val, vs, test, ts in rows:
        a, b = call(val, vs), call(test, ts)
        out[label] = {"validation": fmt(val["mae_diff"], val["mae_interval"]),
                      "validation reading": a,
                      "test": fmt(test["mae_diff"], test["mae_interval"]),
                      "test reading": b, "holds": "yes" if a == b else "no"}
    table = pd.DataFrame.from_dict(out, orient="index")
    table.index.name = "MAE difference (min)"
    return table


# ---- storm days and the radar gap ---------------------------------------------------------------

def storm_facts_table(cfg: dict | None = None) -> pd.DataFrame:
    """Storm days (thunderstorm at the origin that day) on validation and on the test months."""
    cfg = cfg or load_config()
    out = {}
    for name, preds in (("validation", load_unimodal(config_run(FULL), cfg).predictions),
                        ("test months", test_frame(cfg, config_run(FULL)))):
        storm = preds[preds["aux_origin_storm_day"].astype(bool)]
        out[name] = {"storm-day flights": f"{len(storm):,}",
                     "share of flights": f"{len(storm) / len(preds):.1%}",
                     "days": int(storm["id_date"].nunique()),
                     "hub-days": int(storm[["id_date", "id_origin"]].drop_duplicates().shape[0]),
                     "late (%)": f"{100 * storm['y_dep_del15'].mean():.1f}",
                     "mean delay (min)": f"{storm['y_dep_delay'].mean():.1f}"}
    table = pd.DataFrame.from_dict(out, orient="index")
    table.index.name = "storm days"
    return table


def storm_table(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """On the storm-day flights: test MAE, ROC-AUC and mean prediction of XGBoost, the average
    and the weather configurations; each configuration minus the full fusion on the test storm
    days and on the validation storm days (day-block intervals over the storm days)."""
    cfg = cfg or load_config()
    full = config_run(FULL, seed)
    val_preds = load_unimodal(full, cfg).predictions
    val_storm = val_preds.loc[val_preds["aux_origin_storm_day"].astype(bool), "id_flight_key"]
    models = [("XGBoost (Phase 2)", "xgboost"), (f"{AVERAGE_LABEL} (production)",
                                                 production.AVERAGE_RUN)]
    models += [(ablation.config_label(s), config_run(s, seed))
               for s in report_phase4.STORM_CONFIGS]
    rows = {}
    for label, model in models:
        f = test_frame(cfg, model)
        storm = f[f["aux_origin_storm_day"].astype(bool)]
        row = {"storm MAE": metrics.mae(storm["y_dep_delay"], storm["pred_delay"]),
               "storm ROC-AUC": metrics.roc_auc(storm["y_dep_del15"], storm["pred_late15"]),
               "mean prediction": float(storm["pred_delay"].mean())}
        if model.startswith("p4_cross") and model != full:
            c = test_compare(cfg, full, model, storm=True)
            v = compare_two(full, model, cfg=cfg, flights=val_storm)
            row |= {"minus all (test)": fmt(c["mae_diff"], c["mae_interval"], 2),
                    "minus all (validation)": fmt(v["mae_diff"], v["mae_interval"], 2)}
        rows[label] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out = out.round({"storm MAE": 2, "storm ROC-AUC": 4, "mean prediction": 2})
    out.index.name = f"test storm days, seed {seed}"
    return out.astype(object).where(out.notna(), "–")


def gap_flights(cfg: dict) -> pd.DataFrame:
    return pd.read_parquet(results_dir(cfg) / test_inputs.FLIGHTS_FILE)


def gap_facts(cfg: dict | None = None) -> dict:
    cfg = cfg or load_config()
    g = gap_flights(cfg)
    gap = g[g["radar_gap"]]
    return {"flights": int(len(gap)), "origin": int(gap["o_radar_gap"].sum()),
            "destination_only": int((gap["d_radar_gap"] & ~gap["o_radar_gap"]).sum()),
            "days": sorted(str(d.date()) for d in gap["id_date"].unique()),
            "test_flights": int(len(g))}


GAP_MODELS = (("XGBoost (Phase 2)", "xgboost"),
              (f"{AVERAGE_LABEL} (production)", production.AVERAGE_RUN),
              ("Fusion: all modalities", config_run(FULL)),
              ("Fusion: without radar slots", config_run(FusionSpec(("tabular", "rotation",
                                                                     "text")))),
              ("Fusion: radar source removed", config_run(FusionSpec(drop_sources=("radar",)))),
              ("Radar alone: ResNet18 (Phase 3)", "p3_radar_resnet18"))


def gap_table(cfg: dict | None = None) -> pd.DataFrame:
    """The April 2026 radar-gap flights (a radar frame missing because the image is missing on
    the server): each model's MAE and ROC-AUC there, and its MAE minus XGBoost's on those flights
    and on every test flight."""
    cfg = cfg or load_config()
    keys = set(gap_flights(cfg).query("radar_gap")["id_flight_key"])
    xgb = test_frame(cfg, "xgboost")
    in_gap = xgb["id_flight_key"].isin(keys)
    xgb_gap = metrics.mae(xgb.loc[in_gap, "y_dep_delay"], xgb.loc[in_gap, "pred_delay"])
    xgb_all = metrics.mae(xgb["y_dep_delay"], xgb["pred_delay"])
    rows = {}
    for label, model in GAP_MODELS:
        f = production.aligned(xgb, test_frame(cfg, model))
        g = f[in_gap.to_numpy()]
        rows[label] = {"gap MAE": metrics.mae(g["y_dep_delay"], g["pred_delay"]),
                       "gap ROC-AUC": metrics.roc_auc(g["y_dep_del15"], g["pred_late15"]),
                       "minus XGBoost (gap)": metrics.mae(g["y_dep_delay"], g["pred_delay"])
                       - xgb_gap,
                       "minus XGBoost (all test)": metrics.mae(f["y_dep_delay"], f["pred_delay"])
                       - xgb_all}
    out = pd.DataFrame.from_dict(rows, orient="index").round(
        {"gap MAE": 2, "gap ROC-AUC": 4, "minus XGBoost (gap)": 2, "minus XGBoost (all test)": 3})
    out.index.name = f"radar-gap flights ({int(in_gap.sum()):,})"
    return out


# ---- calibration and cost at the frozen thresholds ----------------------------------------------

def alerts_cost_table(cfg: dict | None = None) -> pd.DataFrame:
    """Calibration and alerts of XGBoost, the fusion and the production average at their frozen
    thresholds, with the two reference rules (no alert, an alert on every flight)."""
    cfg = cfg or load_config()
    costs = production.read_freeze(cfg)["costs"]
    rows = {}
    for label, run in PRODUCTION_ROWS:
        r = _row(cfg, production.XGB_RUN if run == "xgboost" else run,
                 {"xgboost": "xgboost", xgb_embeddings.RUN: "xgboost_embeddings",
                  production.AVERAGE_RUN: "average"}.get(run, "fusion"))
        rows[label] = {k: r[k] for k in ("ECE", "threshold", "precision", "recall",
                                          "cost threshold", "cost / 1,000")}
    late = test_frame(cfg, "xgboost")["y_dep_del15"].mean()
    rows["No alert"] = {"cost / 1,000": 1000 * late * costs["cost_missed_delay"]}
    rows["Alert on every flight"] = {"precision": late, "recall": 1.0,
                                     "cost / 1,000": 1000 * (1 - late)
                                     * costs["cost_false_alarm"]}
    out = _format(pd.DataFrame.from_dict(rows, orient="index"),
                  {"ECE": 4, "threshold": 3, "precision": 3, "recall": 3, "cost threshold": 3,
                   "cost / 1,000": 1})
    out.columns = ["ECE", "best-F1 threshold", "precision", "recall", "cost threshold",
                   "cost / 1,000"]
    out.index.name = "test months, frozen thresholds"
    return out


def worse_than_xgboost_table(cfg: dict | None = None) -> pd.DataFrame:
    """Every place where the production average scores worse than XGBoost on the test months:
    MAE, MAE on the late flights and ROC-AUC per month, hub and storm / clear day, and the
    next-leg scores (one row per worse score)."""
    cfg = cfg or load_config()
    x = test_metrics(cfg, production.XGB_RUN)
    a = test_metrics(cfg, production.AVERAGE_RUN)
    gx = pd.DataFrame(x["groups"]["xgboost"]).set_index(["grouping", "group"])
    ga = pd.DataFrame(a["groups"]).set_index(["grouping", "group"])
    names = {"mae": "MAE (min)", "mae_late": "MAE, late flights (min)", "roc_auc": "ROC-AUC"}
    rows = []
    for (grouping, group), row in gx.iterrows():
        if grouping == "event_day":
            continue
        for key, label in names.items():
            worse = (ga.loc[(grouping, group), key] < row[key] if key == "roc_auc"
                     else ga.loc[(grouping, group), key] > row[key])
            if worse:
                rows.append({"where": "all flights" if grouping == "all" else
                             f"{grouping.replace('origin_weather', 'origin')}: {group}",
                             "score": label, "XGBoost": row[key],
                             "average": ga.loc[(grouping, group), key]})
    for key, label in (("mae", "next-leg MAE (min)"), ("mae_late", "next-leg MAE, late (min)"),
                       ("roc_auc", "next-leg ROC-AUC")):
        xv, av = x["next_leg"]["xgboost"][key], a["next_leg"][key]
        if (av < xv) if key == "roc_auc" else (av > xv):
            rows.append({"where": "next legs", "score": label, "XGBoost": xv, "average": av})
    out = pd.DataFrame(rows)
    if out.empty:
        return pd.DataFrame({"where": ["nowhere"]}).set_index("where")
    out["difference"] = out["average"] - out["XGBoost"]
    out = out.set_index(["where", "score"]).round(4)
    out.index.names = ["average worse than XGBoost (test)", "score"]
    return out


def shift_table(cfg: dict | None = None) -> pd.DataFrame:
    """Validation vs test for the production candidates: MAE, ECE, F1 and cost at the frozen
    thresholds."""
    cfg = cfg or load_config()
    rows = {}
    for label, run in PRODUCTION_ROWS:
        model = {"xgboost": "xgboost", xgb_embeddings.RUN: "xgboost_embeddings",
                 production.AVERAGE_RUN: "average"}.get(run, "fusion")
        source = production.XGB_RUN if run == "xgboost" else run
        val = production.scores_of(cfg, source, "xgboost" if run == "xgboost" else None)
        r = _row(cfg, source, model)
        rows[label] = {"ECE val / test": f"{val['ece']:.4f} / {r['ECE']:.4f}",
                       "F1 val / test": f"{val['f1']:.3f} / {r['F1']:.3f}",
                       "cost val / test": f"{val['cost_per_1000']:.1f} / "
                                          f"{r['cost / 1,000']:.1f}",
                       "late share test": f"{test_frame(cfg, 'xgboost')['y_dep_del15'].mean():.1%}"}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "validation / test, frozen thresholds"
    return out


def reliability_chart(cfg: dict | None = None):
    """Share of flights really late vs predicted chance, on the test months, for XGBoost, the
    fusion and the production average (bins of 0.1; the diagonal = perfect calibration)."""
    cfg = cfg or load_config()
    fig, ax = plt.subplots(figsize=(5.4, 4.4))
    ax.plot([0, 1], [0, 1], color="#cccccc", linewidth=1, zorder=1)
    for label, run in ((FUSION_LABEL, production.FUSION_RUN),
                       (AVERAGE_LABEL, production.AVERAGE_RUN), ("XGBoost (Phase 2)", "xgboost")):
        m = test_metrics(cfg, production.XGB_RUN if run == "xgboost" else run)
        table = pd.DataFrame(m["reliability"]["xgboost"] if run == "xgboost"
                             else m["reliability"])
        xgb = run == "xgboost"          # drawn last, dashed: it lies almost on the average
        ax.plot(table["predicted"], table["observed"], marker="o", markersize=3 if xgb else 4,
                linewidth=1.4 if xgb else 1.8, linestyle="--" if xgb else "-",
                color="#555555" if xgb else COLORS[run], label=label, zorder=3 if xgb else 2)
    ax.set_xlabel("predicted chance of a 15+ min delay")
    ax.set_ylabel("share of flights really late")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.grid(color="#eeeeee", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Test months: calibration (bins of 0.1)", fontsize=10)
    fig.tight_layout()
    plt.close(fig)
    return fig

