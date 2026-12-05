"""Tables and charts of notebook 06 (Phase 4), read from the saved fusion runs
(python -m src.models.fusion) and, for context, the Phase 2-3 runs on the same validation
flights. Nothing here trains a model.

Part 1, the architecture: the fusion rule in docs/learning_log.md keeps late fusion unless a
challenger (cross-attention, gated) has a 95 % day-block interval of MAE(challenger) -
MAE(late fusion) on validation entirely below 0; if several pass, the lowest validation MAE
wins. The rule decides on seed 2026; seeds 2027 and 2028 show how much a result moves from one
training run to the next. apply_architecture_rule applies the written rule by code.

Versions: the runs _v2 (fusion.VERSION, the default everywhere here) hide a whole source in the
modality dropout (slots + tabular inputs); version 1 (no suffix) hid the slots only and is kept
for the old-vs-new comparison. outage_table reads the outage checks (fusion.score_hidden).

Part 2, which modalities matter (reported, never used to choose): every configuration of
src/models/ablation.py with the chosen architecture, seeds 2026-2028; each one minus the full
fusion at seed 2026 (day-block bootstrap). A difference is called meaningful only if its 95 %
interval excludes 0 AND it is larger than the seed spread = the larger of the two models' MAE
ranges over the three seeds (is_meaningful).

Part 2, which model goes to production: XGBoost (main_2024_2025) stays unless a challenger (the
chosen fusion, XGBoost + compressed embeddings, their equal-weight average) has a 95 % interval
of MAE(challenger) - MAE(XGBoost) entirely below 0; several -> the lowest validation MAE
(apply_production_rule; production_decision feeds the freeze in src/models/production.py).
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingest.utils import load_config
from src.models import ablation, metrics
from src.models.fusion import (
    ARCHITECTURES,
    DECISION_SEED,
    SEEDS,
    VERSION,
    FusionSpec,
    default_run_name,
)
from src.models.report import MAIN_RUN, load_run
from src.models.report_phase3 import N_BOOT, compare_two, load_unimodal
from src.models.tracking import run_dir

ARCH_LABELS = {"late": "Late fusion", "cross_attention": "Cross-attention", "gated": "Gated"}
DEFAULT_ARCH = "late"
CHALLENGERS = ("cross_attention", "gated")
# fixed categorical order, one colour per architecture (validated palette, first three slots)
ARCH_COLORS = {"late": "#257de0", "cross_attention": "#f47230", "gated": "#00b894"}
REFERENCE_GRAY = "#8c8c8c"
SEED_MARKERS = {2026: "o", 2027: "s", 2028: "^"}
SEED_OFFSET = {2026: -0.15, 2027: 0.0, 2028: 0.15}
# words the written rule must contain before the code applies it
RULE_WORDS = ("late fusion", "cross-attention", "gated", "mae", "validation",
              "entirely below 0", "lowest validation mae", "seed 2026")


def arch_run(arch: str, seed: int, version: int = VERSION) -> str:
    """Run name of the all-modality model of one architecture, seed and version."""
    return default_run_name(arch, FusionSpec(), seed, version)


def load_fusion(arch: str, seed: int, cfg: dict | None = None, version: int = VERSION):
    return load_unimodal(arch_run(arch, seed, version), cfg)


def _all_runs(cfg: dict, version: int = VERSION) -> dict:
    """{(arch, seed): run or None}."""
    return {(a, s): load_fusion(a, s, cfg, version) for a in ARCHITECTURES for s in SEEDS}


# ---- the runs -----------------------------------------------------------------------------------

def architecture_table(cfg: dict | None = None, version: int = VERSION) -> pd.DataFrame:
    """Every architecture and seed on the validation flights: MAE, ROC-AUC, PR-AUC (delay of
    this flight) and the next-leg MAE (propagation, next_label_ok flights)."""
    cfg = cfg or load_config()
    rows = []
    for (arch, seed), run in _all_runs(cfg, version).items():
        row = {"architecture": ARCH_LABELS[arch], "seed": seed}
        if run is None:
            rows.append({**row, "MAE (min)": np.nan})
            continue
        m, nl = run.metrics["model"], run.metrics["next_leg"]
        rows.append({**row, "MAE (min)": m["mae"], "ROC-AUC": m["roc_auc"],
                     "PR-AUC": m["pr_auc"], "next-leg MAE": nl["mae"]})
    table = pd.DataFrame(rows).set_index(["architecture", "seed"])
    return table.round({"MAE (min)": 3, "ROC-AUC": 4, "PR-AUC": 4, "next-leg MAE": 3})


def training_table(cfg: dict | None = None, version: int = VERSION) -> pd.DataFrame:
    """How long each run trained: best epoch / epochs, training minutes, network size."""
    cfg = cfg or load_config()
    rows = []
    for (arch, seed), run in _all_runs(cfg, version).items():
        if run is None:
            continue
        t = run.metrics["training"]
        rows.append({"architecture": ARCH_LABELS[arch], "seed": seed,
                     "best epoch": f"{t['best_epoch']} of {t['epochs']}",
                     "train (min)": round(t["train_seconds"] / 60, 1),
                     "parameters": f"{run.settings['n_params']:,}",
                     "peak RAM (GB)": run.metrics["memory"]["peak_gb"]})
    return pd.DataFrame(rows).set_index(["architecture", "seed"])


def seed_spread_table(cfg: dict | None = None, version: int = VERSION) -> pd.DataFrame:
    """Per architecture over the three seeds: mean MAE, its spread (largest - smallest), and
    the spreads of ROC-AUC and of the next-leg MAE."""
    table = architecture_table(cfg, version).reset_index()
    rows = []
    for arch in ARCHITECTURES:
        part = table[table["architecture"].eq(ARCH_LABELS[arch])].dropna(subset=["MAE (min)"])
        if part.empty:
            continue
        rows.append({"architecture": ARCH_LABELS[arch], "seeds": len(part),
                     "MAE mean": part["MAE (min)"].mean(),
                     "MAE spread": part["MAE (min)"].max() - part["MAE (min)"].min(),
                     "ROC-AUC spread": part["ROC-AUC"].max() - part["ROC-AUC"].min(),
                     "next-leg MAE spread": part["next-leg MAE"].max()
                     - part["next-leg MAE"].min()})
    out = pd.DataFrame(rows).set_index("architecture")
    return out.round({"MAE mean": 3, "MAE spread": 3, "ROC-AUC spread": 4,
                      "next-leg MAE spread": 3})


def context_table(cfg: dict | None = None) -> pd.DataFrame:
    """Context on the same validation flights (no decision here): constant, XGBoost and the
    two Phase 3 networks the fusion is built from."""
    cfg = cfg or load_config()
    main = load_run(MAIN_RUN, cfg)
    preds = main.predictions()
    y, y15 = preds["y_dep_delay"], preds["y_dep_del15"]
    nxt = main.metrics["next_leg"]
    rows = {"Constant": {"MAE (min)": metrics.mae(y, preds["pred_constant_delay"]),
                         "ROC-AUC": 0.5, "PR-AUC": metrics.pr_auc(y15, preds["pred_constant_late"]),
                         "next-leg MAE": nxt["constant"]["mae"]},
            "XGBoost (Phase 2)": {"MAE (min)": metrics.mae(y, preds["pred_xgb_delay"]),
                                  "ROC-AUC": metrics.roc_auc(y15, preds["pred_xgb_late15"]),
                                  "PR-AUC": metrics.pr_auc(y15, preds["pred_xgb_late15"]),
                                  "next-leg MAE": nxt["xgboost"]["mae"]}}
    for label, name in (("Tabular MLP (Phase 3)", "p3_tabular_mlp"),
                        ("Rotation GRU (Phase 3)", "p3_rotation_gru")):
        run = load_unimodal(name, cfg)
        if run is not None:
            m = run.metrics["model"]
            rows[label] = {"MAE (min)": m["mae"], "ROC-AUC": m["roc_auc"],
                           "PR-AUC": m["pr_auc"], "next-leg MAE": np.nan}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = f"validation ({len(preds):,} flights)"
    table = table.round({"MAE (min)": 3, "ROC-AUC": 4, "PR-AUC": 4, "next-leg MAE": 3})
    return table.astype(object).where(table.notna(), "–")      # no next-leg head: "–"


def inputs_table(cfg: dict | None = None, seed: int = DECISION_SEED,
                 version: int = VERSION) -> pd.DataFrame:
    """What the all-modality fusion sees, and the share of training flights where each part is
    present (the rest is masked)."""
    run = load_fusion(DEFAULT_ARCH, seed, cfg, version)
    i, share = run.inputs, run.metrics["present_share_train"]
    prep = i["prep"]
    n_numbers = len(prep["numeric"]) + len(prep["reported"]) + len(prep["missing"])

    def pct(*slots) -> str:
        return " / ".join(f"{100 * share[f'{s}_present_train']:.1f}" for s in slots) + " %"

    rows = [
        ("Tabular", f"{len(i['features'])} inputs ({n_numbers} numbers, "
                    f"{len(prep['categorical'])} categories)", "100 %"),
        ("Rotation", "up to 8 earlier legs (GRU)", pct("rotation")),
        ("Text", "METAR, TAF x origin, destination (MiniLM)",
         pct("o_metar", "o_taf", "d_metar", "d_taf")),
        ("Radar", "origin, destination (ResNet18)", pct("o_radar", "d_radar")),
    ]
    return pd.DataFrame(rows, columns=["modality", "input", "present (training)"]
                        ).set_index("modality")


# ---- the rule -----------------------------------------------------------------------------------

def architecture_comparisons(cfg: dict | None = None, seed: int = DECISION_SEED,
                             version: int = VERSION) -> dict:
    """{challenger: compare_two(late fusion, challenger)} on validation, one seed: day-block
    bootstrap of MAE and ROC-AUC differences challenger - late fusion (same flights)."""
    return {arch: compare_two(arch_run(DEFAULT_ARCH, seed, version),
                              arch_run(arch, seed, version), cfg=cfg)
            for arch in CHALLENGERS}


def rule_table(comparisons: dict) -> pd.DataFrame:
    """The numbers the rule looks at: challenger - late fusion, with 95 % intervals."""
    rows = []
    for arch, c in comparisons.items():
        rows.append({"difference": f"{ARCH_LABELS[arch]} - late fusion",
                     "MAE diff (min)": round(c["mae_diff"], 3),
                     "MAE 95 % interval": f"[{c['mae_interval'][0]:+.3f}, "
                                          f"{c['mae_interval'][1]:+.3f}]",
                     "ROC-AUC diff": round(c["auc_diff"], 4),
                     "ROC-AUC 95 % interval": f"[{c['auc_interval'][0]:+.4f}, "
                                              f"{c['auc_interval'][1]:+.4f}]"})
    return pd.DataFrame(rows).set_index("difference")


def choose_architecture(comparisons: dict, maes: dict) -> tuple[str, list[str]]:
    """(architecture used, challengers that pass). A challenger passes when the upper end of
    its MAE interval (challenger - late fusion) is below 0; among several, the lowest MAE."""
    passed = [arch for arch, c in comparisons.items() if c["mae_interval"][1] < 0]
    if not passed:
        return DEFAULT_ARCH, []
    return min(passed, key=lambda arch: maes[arch]), passed


def check_rule_text(rule_text: str) -> None:
    """Stop if the written rule does not name the same candidates, metric and conditions as
    the code."""
    words = rule_text.lower()
    missing = [w for w in RULE_WORDS if w not in words]
    if missing:
        raise ValueError(f"the fusion rule in docs/learning_log.md does not say {missing}: "
                         "update the code to the written rule first")


def apply_architecture_rule(comparisons: dict, rule_text: str, maes: dict) -> str:
    """The conclusion of the architecture part of the fusion rule, applied by code.
    maes = {architecture: validation MAE at the decision seed}."""
    check_rule_text(rule_text)
    chosen, passed = choose_architecture(comparisons, maes)
    lines = []
    for arch, c in comparisons.items():
        low, high = c["mae_interval"]
        lines.append(f"{ARCH_LABELS[arch]} - late fusion: {c['mae_diff']:+.3f} min, 95 % "
                     f"interval [{low:+.3f}, {high:+.3f}] ({c['days']} days) -> "
                     + ("entirely below 0: passes" if high < 0 else
                        "not entirely below 0: does not pass"))
    if passed:
        lines.append(f"Rule: {', '.join(ARCH_LABELS[a] for a in passed)} pass(es); the lowest "
                     f"validation MAE is {ARCH_LABELS[chosen]} -> {ARCH_LABELS[chosen]} replaces "
                     "late fusion.")
    else:
        lines.append("Rule: no challenger passes -> late fusion stays.")
    return "\n".join(lines)


def decision_maes(cfg: dict | None = None, seed: int = DECISION_SEED,
                  version: int = VERSION) -> dict:
    """{architecture: validation MAE} at the decision seed."""
    return {arch: load_fusion(arch, seed, cfg, version).metrics["model"]["mae"]
            for arch in ARCHITECTURES}


# ---- old (slots-only dropout) vs new (whole-source dropout) ------------------------------------

def old_vs_new_table(cfg: dict | None = None) -> pd.DataFrame:
    """Per architecture, mean over the three seeds: MAE, ROC-AUC and next-leg MAE with the old
    dropout (slots only) and the new one (whole source)."""
    cfg = cfg or load_config()
    tables = {v: architecture_table(cfg, v).groupby(level="architecture", sort=False).mean()
              for v in (1, VERSION)}
    out = pd.DataFrame({
        "MAE old": tables[1]["MAE (min)"], "MAE new": tables[VERSION]["MAE (min)"],
        "ROC-AUC old": tables[1]["ROC-AUC"], "ROC-AUC new": tables[VERSION]["ROC-AUC"],
        "next-leg old": tables[1]["next-leg MAE"],
        "next-leg new": tables[VERSION]["next-leg MAE"]})
    out.index.name = "mean of 3 seeds"
    return out.round({"MAE old": 3, "MAE new": 3, "ROC-AUC old": 4, "ROC-AUC new": 4,
                      "next-leg old": 3, "next-leg new": 3})


def rule_old_new_table(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """The numbers of the architecture rule (seed 2026) with the old and the new dropout, and
    the decision each gives."""
    rows = []
    for version, label in ((1, "old"), (VERSION, "new")):
        comparisons = architecture_comparisons(cfg, seed, version)
        chosen, _ = choose_architecture(comparisons, decision_maes(cfg, seed, version))
        for arch, c in comparisons.items():
            rows.append({"dropout": label, "difference": f"{ARCH_LABELS[arch]} - late",
                         "MAE diff (min)": round(c["mae_diff"], 3),
                         "MAE 95 % interval": f"[{c['mae_interval'][0]:+.3f}, "
                                              f"{c['mae_interval'][1]:+.3f}]",
                         "decision": ARCH_LABELS[chosen]})
    return pd.DataFrame(rows).set_index(["dropout", "difference"])


# ---- outage check (all radar hidden on every validation flight) --------------------------------

def outage_name(arch: str, seed: int = DECISION_SEED, version: int = VERSION,
                hidden: str = "radar") -> str:
    return f"{arch_run(arch, seed, version)}_outage_{hidden}"


def outage_table(arch: str, cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """The chosen fusion (new dropout) scored on validation as trained and with all radar hidden
    (slots + radar inputs at their Gold missing values), next to the same check of the same
    architecture trained with the old dropout (slots only): only the dropout differs."""
    cfg = cfg or load_config()
    rows = []
    for version, label in ((VERSION, f"{ARCH_LABELS[arch]}, new dropout"),
                           (1, f"{ARCH_LABELS[arch]}, old dropout")):
        name = outage_name(arch, seed, version)
        path = run_dir(cfg, name) / "metrics.json"
        if not path.exists():
            continue
        m = json.loads(path.read_text(encoding="utf-8"))
        for scoring, key in (("as trained", "normal"), ("radar hidden", "hidden"),
                             ("change", "difference")):
            s = m[key]
            rows.append({"model": label, "scoring": scoring, "MAE (min)": s["mae"],
                         "ROC-AUC": s["roc_auc"], "PR-AUC": s["pr_auc"],
                         "storm-day MAE": s["mae_storm"], "next-leg MAE": s["next_mae"]})
    table = pd.DataFrame(rows).set_index(["model", "scoring"])
    return table.round({"MAE (min)": 3, "ROC-AUC": 4, "PR-AUC": 4, "storm-day MAE": 3,
                        "next-leg MAE": 3})


# ---- gate weights -------------------------------------------------------------------------------

def gate_weights_table(cfg: dict | None = None, version: int = VERSION) -> pd.DataFrame:
    """Average weight the gated fusion gives each modality, per seed: over all validation
    flights, and over the flights where the modality is present."""
    cfg = cfg or load_config()
    rows = []
    for seed in SEEDS:
        run = load_fusion("gated", seed, cfg, version)
        if run is None or not run.metrics.get("gate_weights"):
            continue
        g = run.metrics["gate_weights"]
        for label, key in (("all flights", "mean"), ("when present", "mean_when_present")):
            rows.append({"seed": seed, "average weight": label,
                         **{m: g[key][m] for m in g[key]}})
    table = pd.DataFrame(rows).set_index(["seed", "average weight"])
    return table.round(3)


# ---- part 2: which modalities matter? ----------------------------------------------------------

def config_run(spec: FusionSpec, seed: int = DECISION_SEED) -> str:
    """Run name of one part-2 configuration (the chosen architecture, version 2)."""
    return default_run_name(ablation.ARCH, spec, seed)


def _config_runs(cfg: dict, seed: int) -> dict:
    """{label: run or None} of every part-2 configuration at one seed."""
    return {ablation.config_label(s): load_unimodal(config_run(s, seed), cfg)
            for s in ablation.CONFIGS}


def configurations_table(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """What each part-2 configuration sees: tabular inputs (of the 82), METAR / TAF and radar
    numbers among them, the rotation GRU, text and radar slots."""
    cfg = cfg or load_config()
    rows = {}
    for label, run in _config_runs(cfg, seed).items():
        if run is None:
            continue
        features = run.inputs["features"]
        slots = [s["modality"] for s in run.inputs["slots"]]
        rows[label] = {"tabular inputs": len(features),
                       "weather numbers": sum(c.startswith(("x_o_", "x_d_")) for c in features),
                       "rotation": "yes" if run.inputs["sequence"] else "no",
                       "text slots": slots.count("text"), "radar slots": slots.count("radar")}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "fusion configuration"
    return out


def _scores_row(m: dict, next_mae) -> dict:
    return {"MAE (min)": m["mae"], "storm-day MAE": m["mae_storm"], "ROC-AUC": m["roc_auc"],
            "ECE": m.get("ece"), "next-leg MAE": next_mae, "threshold": m.get("threshold"),
            "precision": m.get("precision"), "recall": m.get("recall"), "F1": m.get("f1"),
            "cost / 1,000": m.get("cost_per_1000")}


def ablation_scores(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """Every score of the plan's ablation table for the naive rule, XGBoost and every part-2
    configuration (fusion, one seed), on the same validation flights."""
    cfg = cfg or load_config()
    main = load_run(MAIN_RUN, cfg)
    rows = {"Naive upstream (rule)": _scores_row(main.metrics["models"]["naive_upstream"],
                                                 np.nan),
            "XGBoost (Phase 2)": _scores_row(main.metrics["models"]["xgboost"],
                                             main.metrics["next_leg"]["xgboost"]["mae"])}
    for label, run in _config_runs(cfg, seed).items():
        if run is not None:
            rows[f"Fusion: {label}"] = _scores_row(run.metrics["model"],
                                                   run.metrics["next_leg"]["mae"])
    return pd.DataFrame.from_dict(rows, orient="index")


def _format(table: pd.DataFrame, columns: list[str], decimals: dict) -> pd.DataFrame:
    out = table[columns].astype(float).round(decimals)
    return out.astype(object).where(out.notna(), "–")


def accuracy_table(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """Delay in minutes, ranking, calibration and next leg (seed 2026)."""
    out = _format(ablation_scores(cfg, seed), ["MAE (min)", "storm-day MAE", "ROC-AUC", "ECE",
                                               "next-leg MAE"],
                  {"MAE (min)": 3, "storm-day MAE": 2, "ROC-AUC": 4, "ECE": 4,
                   "next-leg MAE": 3})
    out.index.name = f"validation, seed {seed}"
    return out


def alerts_table(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """Alerts at the best-F1 threshold (precision, recall) and the cost per 1,000 flights at
    the cheapest threshold, both chosen on validation (seed 2026)."""
    out = _format(ablation_scores(cfg, seed), ["threshold", "precision", "recall", "F1",
                                               "cost / 1,000"],
                  {"threshold": 3, "precision": 3, "recall": 3, "F1": 3, "cost / 1,000": 1})
    out.index.name = f"validation, seed {seed}"
    return out


def seed_values(cfg: dict | None = None) -> dict:
    """{label: DataFrame (one row per seed: MAE, ROC-AUC, next-leg MAE)} of every
    configuration."""
    cfg = cfg or load_config()
    out = {}
    for spec in ablation.CONFIGS:
        rows = []
        for seed in SEEDS:
            run = load_unimodal(config_run(spec, seed), cfg)
            if run is not None:
                rows.append({"seed": seed, "MAE": run.metrics["model"]["mae"],
                             "ROC-AUC": run.metrics["model"]["roc_auc"],
                             "next-leg MAE": run.metrics["next_leg"]["mae"]})
        out[ablation.config_label(spec)] = pd.DataFrame(rows)
    return out


def seed_table(cfg: dict | None = None) -> pd.DataFrame:
    """Per configuration over its seeds: mean and range (largest - smallest) of the MAE and the
    ROC-AUC, and the mean next-leg MAE."""
    rows = {}
    for label, v in seed_values(cfg).items():
        if v.empty:
            continue
        rows[label] = {"seeds": len(v), "MAE mean": v["MAE"].mean(),
                       "MAE range": v["MAE"].max() - v["MAE"].min(),
                       "ROC-AUC mean": v["ROC-AUC"].mean(),
                       "ROC-AUC range": v["ROC-AUC"].max() - v["ROC-AUC"].min(),
                       "next-leg mean": v["next-leg MAE"].mean()}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "fusion configuration"
    return out.round({"MAE mean": 3, "MAE range": 3, "ROC-AUC mean": 4, "ROC-AUC range": 4,
                      "next-leg mean": 3})


def difference_spreads(cfg: dict | None = None) -> dict:
    """{label: seed spread of its difference to the full fusion} = the larger of the two
    models' MAE ranges over the three seeds."""
    values = seed_values(cfg)
    full = values[ablation.config_label(FusionSpec())]
    full_range = full["MAE"].max() - full["MAE"].min()
    return {label: max(full_range, v["MAE"].max() - v["MAE"].min())
            for label, v in values.items() if not v.empty}


def is_meaningful(comparison: dict, spread: float) -> bool:
    """A difference is meaningful only if its 95 % interval excludes 0 AND it is larger (in
    absolute value) than the seed spread."""
    low, high = comparison["mae_interval"]
    return (high < 0 or low > 0) and abs(comparison["mae_diff"]) > spread


def ablation_comparisons(cfg: dict | None = None, seed: int = DECISION_SEED) -> dict:
    """{label: compare_two(full fusion, configuration)} at one seed: day-block bootstrap of the
    MAE and ROC-AUC differences configuration - full fusion (same flights)."""
    full = config_run(FusionSpec(), seed)
    return {ablation.config_label(s): compare_two(full, config_run(s, seed), cfg=cfg)
            for s in ablation.CONFIGS if s != FusionSpec()
            if load_unimodal(config_run(s, seed), cfg) is not None}


def differences_table(comparisons: dict, spreads: dict) -> pd.DataFrame:
    """Each configuration - the full fusion (seed 2026): MAE difference, its interval, the seed
    spread, whether the difference is meaningful, the ROC-AUC difference."""
    rows = {}
    for label, c in comparisons.items():
        low, high = c["mae_interval"]
        rows[label] = {"MAE diff": round(c["mae_diff"], 3),
                       "95 % interval": f"[{low:+.3f}, {high:+.3f}]",
                       "seed spread": round(spreads[label], 3),
                       "meaningful": "yes" if is_meaningful(c, spreads[label]) else "no",
                       "ROC-AUC diff": round(c["auc_diff"], 4)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "minus the full fusion"
    return out


STORM_CONFIGS = (FusionSpec(), FusionSpec(("tabular", "rotation", "text")),
                 FusionSpec(drop_sources=("radar",)), FusionSpec(("tabular", "rotation", "radar")),
                 FusionSpec(drop_sources=("text",)), FusionSpec(drop_sources=("text", "radar")))


def storm_facts(cfg: dict | None = None) -> dict:
    """The validation storm days (thunderstorm at the origin that day): flights, days, real
    delays."""
    preds = load_unimodal(config_run(FusionSpec()), cfg).predictions
    storm = preds[preds["aux_origin_storm_day"].astype(bool)]
    return {"flights": len(storm), "days": int(storm["id_date"].nunique()),
            "hub_days": int(storm[["id_date", "id_origin"]].drop_duplicates().shape[0]),
            "late_share": float(storm["y_dep_del15"].mean()),
            "mean_delay": float(storm["y_dep_delay"].mean()),
            "median_delay": float(storm["y_dep_delay"].median()),
            "late_share_all": float(preds["y_dep_del15"].mean())}


def storm_table(cfg: dict | None = None, seed: int = DECISION_SEED) -> pd.DataFrame:
    """On the storm-day flights only: MAE, ROC-AUC and mean predicted delay with and without
    each weather source, and the MAE difference to the full fusion (day-block interval over
    the storm days)."""
    cfg = cfg or load_config()
    full = config_run(FusionSpec(), seed)
    rows = {}
    for spec in STORM_CONFIGS:
        run = load_unimodal(config_run(spec, seed), cfg)
        if run is None:
            continue
        p = run.predictions
        storm = p[p["aux_origin_storm_day"].astype(bool)]
        row = {"storm MAE": metrics.mae(storm["y_dep_delay"], storm["pred_delay"]),
               "storm ROC-AUC": metrics.roc_auc(storm["y_dep_del15"], storm["pred_late15"]),
               "mean prediction": float(storm["pred_delay"].mean())}
        if spec != FusionSpec():
            c = compare_two(full, config_run(spec, seed), cfg=cfg,
                            flights=storm["id_flight_key"])
            low, high = c["mae_interval"]
            row |= {"MAE diff vs all": c["mae_diff"],
                    "95 % interval": f"[{low:+.3f}, {high:+.3f}]"}
        rows[ablation.config_label(spec)] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = f"storm days, seed {seed}"
    out = out.round({"storm MAE": 2, "storm ROC-AUC": 4, "mean prediction": 2,
                     "MAE diff vs all": 3})
    return out.astype(object).where(out.notna(), "–")


# ---- part 2: which model goes to production? ---------------------------------------------------

PRODUCTION_DEFAULT = "xgboost"
# words the written rule must contain before the code applies its production part
PRODUCTION_RULE_WORDS = ("production model", "xgboost", "compressed", "equal-weight average",
                         "entirely below 0", "lowest validation mae")


def production_challengers() -> dict:
    """{run name: label} of the challengers of XGBoost (main_2024_2025)."""
    from src.models import production, xgb_embeddings

    return {production.FUSION_RUN: "Fusion (cross-attention, seed 2026)",
            xgb_embeddings.RUN: "XGBoost + compressed embeddings",
            production.AVERAGE_RUN: "Average of XGBoost and the fusion"}


def production_label(run: str) -> str:
    return "XGBoost (Phase 2)" if run == PRODUCTION_DEFAULT else production_challengers()[run]


def compare_frames(base: pd.DataFrame, other: pd.DataFrame, n_boot: int = N_BOOT,
                   flights=None) -> dict:
    """compare_two for two standard prediction frames (production.model_frame): day-block
    bootstrap of MAE(other) - MAE(base) and ROC-AUC(other) - ROC-AUC(base), same flights."""
    from src.models import production

    other = production.aligned(base, other)
    if flights is not None:
        keep = base["id_flight_key"].isin(pd.Index(flights)).to_numpy()
        base, other = base[keep], other[keep]
    y, y15 = base["y_dep_delay"].to_numpy(), base["y_dep_del15"].to_numpy()
    codes, n_days = metrics.day_codes(base["id_date"])
    mae_a = metrics.DayBlockMean(np.abs(y - base["pred_delay"].to_numpy()), codes, n_days)
    mae_b = metrics.DayBlockMean(np.abs(y - other["pred_delay"].to_numpy()), codes, n_days)
    auc_a = metrics.DayBlockAUC(y15, base["pred_late15"].to_numpy(), codes, n_days)
    auc_b = metrics.DayBlockAUC(y15, other["pred_late15"].to_numpy(), codes, n_days)

    def diff(drawn):
        return mae_b(drawn) - mae_a(drawn), auc_b(drawn) - auc_a(drawn)

    boot = metrics.day_block_bootstrap(base["id_date"], diff, n_boot=n_boot)
    mae_d, auc_d = diff(np.ones(n_days))
    return {"flights": len(y), "days": n_days, "n_boot": n_boot, "mae_diff": mae_d,
            "mae_interval": metrics.interval(boot[:, 0]), "auc_diff": auc_d,
            "auc_interval": metrics.interval(boot[:, 1])}


def production_comparisons(cfg: dict | None = None) -> dict:
    """{challenger run: compare_frames(XGBoost, challenger)} on validation."""
    from src.models import production

    cfg = cfg or load_config()
    xgb = production.model_frame(cfg, PRODUCTION_DEFAULT)
    return {run: compare_frames(xgb, production.model_frame(cfg, run))
            for run in production_challengers()}


def production_maes(cfg: dict | None = None) -> dict:
    """{model: validation MAE} of XGBoost and its challengers."""
    from src.models import production

    cfg = cfg or load_config()
    out = {}
    for run in (PRODUCTION_DEFAULT, *production_challengers()):
        f = production.model_frame(cfg, run)
        out[run] = metrics.mae(f["y_dep_delay"], f["pred_delay"])
    return out


def production_table(cfg: dict | None = None) -> pd.DataFrame:
    """XGBoost and its three challengers on the validation flights."""
    cfg = cfg or load_config()
    rows = {}
    for run in (PRODUCTION_DEFAULT, *production_challengers()):
        if run == PRODUCTION_DEFAULT:
            main = load_run(MAIN_RUN, cfg).metrics
            m, nxt = main["models"]["xgboost"], main["next_leg"]["xgboost"]["mae"]
        else:
            saved = json.loads((run_dir(cfg, run) / "metrics.json").read_text(
                encoding="utf-8"))
            m, nxt = saved["model"], saved["next_leg"]["mae"]
        rows[production_label(run)] = {"MAE (min)": m["mae"], "ROC-AUC": m["roc_auc"],
                                       "next-leg MAE": nxt, "storm-day MAE": m["mae_storm"],
                                       "ECE": m["ece"], "cost / 1,000": m["cost_per_1000"]}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "validation"
    return out.round({"MAE (min)": 3, "ROC-AUC": 4, "next-leg MAE": 3, "storm-day MAE": 2,
                      "ECE": 4, "cost / 1,000": 1})


def production_rule_table(comparisons: dict) -> pd.DataFrame:
    """The numbers the production rule looks at: challenger - XGBoost, with 95 % intervals."""
    rows = {}
    for run, c in comparisons.items():
        rows[f"{production_label(run)} - XGBoost"] = {
            "MAE diff (min)": round(c["mae_diff"], 3),
            "MAE 95 % interval": f"[{c['mae_interval'][0]:+.3f}, {c['mae_interval'][1]:+.3f}]",
            "ROC-AUC diff": round(c["auc_diff"], 4),
            "ROC-AUC 95 % interval": f"[{c['auc_interval'][0]:+.4f}, "
                                     f"{c['auc_interval'][1]:+.4f}]"}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "difference"
    return out


def choose_production(comparisons: dict, maes: dict) -> tuple[str, list[str]]:
    """(production model, challengers that pass). A challenger passes when the upper end of its
    MAE interval (challenger - XGBoost) is below 0; among several, the lowest validation MAE.
    Returns 'xgboost' when none passes."""
    passed = [run for run, c in comparisons.items() if c["mae_interval"][1] < 0]
    if not passed:
        return PRODUCTION_DEFAULT, []
    return min(passed, key=lambda run: maes[run]), passed


def check_production_rule_text(rule_text: str) -> None:
    words = " ".join(rule_text.lower().split())
    missing = [w for w in PRODUCTION_RULE_WORDS if w not in words]
    if missing:
        raise ValueError(f"the production part of the fusion rule does not say {missing}: "
                         "update the code to the written rule first")


def apply_production_rule(comparisons: dict, rule_text: str, maes: dict) -> str:
    """The conclusion of the production part of the fusion rule, applied by code."""
    check_production_rule_text(rule_text)
    chosen, passed = choose_production(comparisons, maes)
    lines = []
    for run, c in comparisons.items():
        low, high = c["mae_interval"]
        lines.append(f"{production_label(run)} - XGBoost: {c['mae_diff']:+.3f} min, 95 % "
                     f"interval [{low:+.3f}, {high:+.3f}] ({c['days']} days) -> "
                     + ("entirely below 0: passes" if high < 0 else
                        "not entirely below 0: does not pass"))
    if passed:
        lines.append(f"Rule: {len(passed)} challenger(s) pass; the lowest validation MAE is "
                     f"{production_label(chosen)} ({maes[chosen]:.3f} min) -> it replaces "
                     "XGBoost as the production model.")
    else:
        lines.append("Rule: no challenger passes -> XGBoost stays the production model.")
    return "\n".join(lines)


def production_decision(cfg: dict | None, rule_text: str) -> dict:
    """The production model by the written rule (used by the freeze)."""
    check_production_rule_text(rule_text)
    comparisons = production_comparisons(cfg)
    maes = production_maes(cfg)
    chosen, passed = choose_production(comparisons, maes)
    return {"run": chosen, "label": production_label(chosen), "passed": passed,
            "validation_mae": maes,
            "comparisons": {run: {"mae_diff": c["mae_diff"], "mae_interval": c["mae_interval"],
                                  "auc_diff": c["auc_diff"], "auc_interval": c["auc_interval"],
                                  "days": c["days"], "n_boot": c["n_boot"]}
                            for run, c in comparisons.items()}}


def thresholds_table(cfg: dict | None = None) -> pd.DataFrame:
    """The thresholds frozen for the test, chosen on validation: best F1 and cheapest cost for
    the stated costs, with the ECE (Phase 2 models, the production challengers)."""
    from src.models import production

    cfg = cfg or load_config()
    rows = {}
    for model in production.PHASE2_MODELS:
        rows[report_model_label(model)] = production.thresholds_of(
            production.scores_of(cfg, MAIN_RUN, model))
    for run, label in production_challengers().items():
        rows[label] = production.thresholds_of(production.scores_of(cfg, run))
    out = pd.DataFrame.from_dict(rows, orient="index")[
        ["best_f1", "cheapest_cost", "ece", "precision", "recall", "cost_per_1000"]]
    out.columns = ["best-F1 threshold", "cost threshold", "ECE", "precision", "recall",
                   "cost / 1,000"]
    out.index.name = "validation"
    out = out.astype(float).round(4).round({"cost / 1,000": 1})
    return out.astype(object).where(out.notna(), "–")


def report_model_label(model: str) -> str:
    return {"constant": "Constant", "naive_upstream": "Naive upstream",
            "naive_buffer": "Naive upstream + buffer", "xgboost": "XGBoost (Phase 2)"}[model]


def freeze_table(cfg: dict | None = None) -> pd.DataFrame:
    """What the freeze manifest lists, per family: models, files, size, the production model."""
    from src.models import production

    cfg = cfg or load_config()
    manifest = production.read_freeze(cfg)
    names = {"phase2": "Phase 2 (rules, XGBoost)", "phase3": "Phase 3 (one modality)",
             "phase4_production": "Phase 4 challengers", "phase4_fusion": "Phase 4 fusion runs"}
    rows = {}
    for family, label in names.items():
        part = [e for e in manifest["models"] if e["family"] == family]
        files = {r["path"]: r["bytes"] for e in part for r in e["files"].values()}
        rows[label] = {"models": len(part), "files": len(files),
                       "size (MB)": round(sum(files.values()) / 1e6, 1),
                       "production": next((e["label"] for e in part if e["production"]), "")}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = f"frozen {manifest['created'][:10]}"
    return out


# ---- charts -------------------------------------------------------------------------------------

def _style(ax) -> None:
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def seeds_chart(cfg: dict | None = None, version: int = VERSION):
    """MAE and next-leg MAE of every architecture and seed (one dot per run), with XGBoost and
    the tabular MLP as grey reference lines on the MAE panel."""
    cfg = cfg or load_config()
    table = architecture_table(cfg, version).reset_index()
    context = context_table(cfg)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    panels = ((axes[0], "MAE (min)", "Delay of this flight: MAE (min)"),
              (axes[1], "next-leg MAE", "Next leg of the aircraft: MAE (min)"))
    for ax, column, title in panels:
        for i, arch in enumerate(ARCHITECTURES):
            part = table[table["architecture"].eq(ARCH_LABELS[arch])].dropna(subset=[column])
            for _, row in part.iterrows():
                x = i + SEED_OFFSET[row["seed"]]          # side by side: no dot hides another
                ax.scatter([x], [row[column]], s=64, color=ARCH_COLORS[arch],
                           marker=SEED_MARKERS[row["seed"]], edgecolor="white", linewidth=1.5,
                           zorder=3)
                if row["seed"] == DECISION_SEED:
                    ax.annotate(f"{row[column]:.2f}", (x, row[column]), xytext=(-8, 0),
                                textcoords="offset points", va="center", ha="right",
                                fontsize=8, color="#444444")
        ax.set_xticks(range(len(ARCHITECTURES)), [ARCH_LABELS[a] for a in ARCHITECTURES])
        ax.set_xlim(-0.5, len(ARCHITECTURES) - 0.4)
        ax.set_title(title, fontsize=10)
        _style(ax)
    for label, style in (("XGBoost (Phase 2)", "--"), ("Tabular MLP (Phase 3)", ":")):
        if label in context.index:
            value = context.loc[label, "MAE (min)"]
            axes[0].axhline(value, color=REFERENCE_GRAY, linestyle=style, linewidth=1.2)
            axes[0].annotate(f"{label} {value:.2f}", (len(ARCHITECTURES) - 0.45, value),
                             fontsize=7, color="#555555", ha="right", va="bottom")
    if "XGBoost (Phase 2)" in context.index:
        value = context.loc["XGBoost (Phase 2)", "next-leg MAE"]
        axes[1].axhline(value, color=REFERENCE_GRAY, linestyle="--", linewidth=1.2)
        axes[1].annotate(f"XGBoost (Phase 2) {value:.2f}", (len(ARCHITECTURES) - 0.45, value),
                         fontsize=7, color="#555555", ha="right", va="bottom")
    handles = [plt.Line2D([], [], marker=SEED_MARKERS[s], linestyle="", color="#666666",
                          markersize=8, label=f"seed {s}") for s in SEEDS]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False, fontsize=8)
    fig.suptitle(f"Validation, three seeds per architecture (values: seed {DECISION_SEED}, "
                 "the seed the rule decides on)", fontsize=11)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    plt.close(fig)       # shown once, as the cell's result
    return fig


def with_tabular() -> list[str]:
    """Labels of the part-2 configurations that keep the tabular inputs."""
    return [ablation.config_label(s) for s in ablation.CONFIGS if "tabular" in s.modalities]


def ablation_chart(comparisons: dict, spreads: dict, keep=None, title: str | None = None):
    """MAE difference of each configuration to the full fusion (seed 2026) with its 95 %
    day-block interval; blue = meaningful (interval excludes 0 AND larger than the seed
    spread), grey = within the noise. The light bar behind each row = +- its seed spread.
    keep = the labels to draw (the configurations without tabular inputs are 0.7-3.3 min worse
    and would squash the scale). title: the chart title (default: the validation one)."""
    labels = [k for k in comparisons if keep is None or k in keep][::-1]   # first on top
    fig, ax = plt.subplots(figsize=(8, 0.42 * len(labels) + 1.2))
    for y, label in enumerate(labels):
        c, spread = comparisons[label], spreads[label]
        low, high = c["mae_interval"]
        color = ARCH_COLORS["late"] if is_meaningful(c, spread) else REFERENCE_GRAY
        ax.barh(y, 2 * spread, left=-spread, height=0.55, color="#ececec", zorder=1)
        ax.plot([low, high], [y, y], color=color, linewidth=2, zorder=2)
        ax.scatter([c["mae_diff"]], [y], s=64, color=color, edgecolor="white", linewidth=1.5,
                   zorder=3)
        ax.annotate(f"{c['mae_diff']:+.3f}", (max(high, spread), y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=8, color="#444444")
    ax.axvline(0, color="#666666", linewidth=1)
    ax.set_yticks(range(len(labels)), labels, fontsize=8)
    ax.set_xlabel("MAE difference to the full fusion (min); right = worse")
    ax.grid(axis="x", color="#e6e6e6", linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    handles = [plt.Line2D([], [], marker="o", color=ARCH_COLORS["late"], label="meaningful"),
               plt.Line2D([], [], marker="o", color=REFERENCE_GRAY, label="within the noise"),
               plt.Rectangle((0, 0), 1, 1, color="#ececec", label="+- seed spread")]
    ax.legend(handles=handles, frameon=False, fontsize=8, loc="upper right")
    ax.set_title(title or f"Validation, seed {DECISION_SEED}: configuration minus the full "
                 "fusion (95 % day-block interval)", fontsize=10)
    fig.tight_layout()
    plt.close(fig)
    return fig


def curves_chart(cfg: dict | None = None, seed: int = DECISION_SEED, version: int = VERSION):
    """Validation loss per epoch of the three architectures at one seed (circle = the epoch
    whose weights are kept)."""
    cfg = cfg or load_config()
    fig, ax = plt.subplots(figsize=(7, 3.6))
    for arch in ARCHITECTURES:
        run = load_fusion(arch, seed, cfg, version)
        if run is None:
            continue
        hist = pd.DataFrame(run.settings["history"])
        ax.plot(hist["epoch"], hist["valid_loss"], color=ARCH_COLORS[arch], linewidth=2,
                label=ARCH_LABELS[arch])
        best = run.settings["best_epoch"]
        value = float(hist.loc[hist["epoch"].eq(best), "valid_loss"].iloc[0])
        ax.scatter([best], [value], s=70, facecolors="white", edgecolors=ARCH_COLORS[arch],
                   linewidths=2, zorder=3)
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss")
    ax.set_title(f"Validation loss per epoch, seed {seed} (circle = weights kept)", fontsize=10)
    ax.legend(frameon=False, fontsize=8)
    _style(ax)
    fig.tight_layout()
    plt.close(fig)
    return fig
