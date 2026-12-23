"""Tables and charts of notebook 05 (Phase 3), read from the saved results of
python -m src.models.train_unimodal (and of the Phase 2 runs for constant and XGBoost).
Nothing here trains a model.

Every comparison is made on the same flights (checked): the validation flights, or the summer
window of the Phase 2 backtest (train 2024-01 -> 2025-05, evaluate 2025-06 -> 08). The encoder
rule in docs/learning_log.md decides the weather encoders on the summer window, with validation
as a no-harm check (docs/project_plan.md §23); apply_encoder_rule applies the written rule by
code. Summer runs reuse the number of epochs of their validation run, and the small CNN of the
summer runs is a twin trained without the summer months (src/models/radar_cnn.py).

Addendum 1: raw text carries the station id and report times, which the tabular inputs already
know, so the text of the fusion is decided between the decoded sentence (default) and the raw
text without station id and times ("raw stripped"), same conditions (ADDENDUM_CHOICES).
no_weather_lookup_table shows how much "where and when" alone predicts.

Addendum 2: EfficientNet-B0 and ConvNeXt-Tiny, each against ResNet18 under the same rule
(ADDENDUM2_CHOICES); if several image challengers pass, the lowest summer MAE wins
(image_encoder_used).
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingest.utils import load_config
from src.models import data, metrics, rules
from src.models.report import MAIN_RUN, SPLIT_COLORS, SUMMER_NO_WEATHER_RUN, SUMMER_RUN, load_run
from src.models.tracking import run_dir

N_BOOT = 1000
# label -> run name of the validation runs (the summer runs add "_summer")
UNIMODAL_RUNS = {
    "Tabular MLP (82 inputs)": "p3_tabular_mlp",
    "Text: raw METAR / TAF (MiniLM)": "p3_text_raw",
    "Text: raw stripped, no station id / times (MiniLM)": "p3_text_raw_stripped",
    "Text: decoded sentences (MiniLM)": "p3_text_decoded",
    "Text reference: parsed weather numbers": "p3_weather_numbers",
    "Radar: ResNet18 ImageNet (frozen)": "p3_radar_resnet18",
    "Radar: small CNN from scratch": "p3_radar_small_cnn",
    "Radar: EfficientNet-B0 ImageNet (frozen)": "p3_radar_efficientnet_b0",
    "Radar: ConvNeXt-Tiny ImageNet (frozen)": "p3_radar_convnext_tiny",
    "Radar reference: radar numbers": "p3_radar_numbers",
}
SUMMER_KINDS = ("text", "weather_numbers", "radar", "radar_numbers")
SUMMER = "_summer"
# the two choices of the encoder rule: (choice, default run, challenger run, default, challenger)
ENCODER_CHOICES = (
    ("Image encoder", "p3_radar_resnet18", "p3_radar_small_cnn", "ResNet18", "small CNN"),
    ("Text form (first result: reported, the addendum decides)", "p3_text_decoded",
     "p3_text_raw", "decoded sentences", "raw text"),
)
# addendum 1: the text form used in the fusion
ADDENDUM_CHOICES = (
    ("Text form (addendum)", "p3_text_decoded", "p3_text_raw_stripped", "decoded sentences",
     "raw stripped"),
)
# addendum 2: two more frozen ImageNet encoders, each against ResNet18; if several image
# challengers pass, the one with the lowest summer-window MAE is used
ADDENDUM2_CHOICES = (
    ("Image encoder (addendum 2): EfficientNet-B0", "p3_radar_resnet18",
     "p3_radar_efficientnet_b0", "ResNet18", "EfficientNet-B0"),
    ("Image encoder (addendum 2): ConvNeXt-Tiny", "p3_radar_resnet18", "p3_radar_convnext_tiny",
     "ResNet18", "ConvNeXt-Tiny"),
)
IMAGE_CHALLENGERS = (ENCODER_CHOICES[0], *ADDENDUM2_CHOICES)
# words the written rule must contain before the code applies it to a challenger
CHALLENGER_WORDS = {"raw stripped": "raw stripped", "EfficientNet-B0": "efficientnet",
                    "ConvNeXt-Tiny": "convnext"}
# reported, never used to decide (the references see more than the texts / images)
REFERENCE_PAIRS = (
    ("p3_weather_numbers", "p3_text_decoded"), ("p3_weather_numbers", "p3_text_raw"),
    ("p3_weather_numbers", "p3_text_raw_stripped"),
    ("p3_radar_numbers", "p3_radar_resnet18"), ("p3_radar_numbers", "p3_radar_small_cnn"),
)
LOOKUP_KEYS = {"origin + destination + local hour": ["x_origin", "x_dest", "x_dep_hour_local"],
               "origin + local hour": ["x_origin", "x_dep_hour_local"]}
WINDOWS = {"summer window 2025-06 -> 08": SUMMER, "validation 2026-01 -> 02": ""}


@dataclass
class UnimodalRun:
    name: str
    metrics: dict
    settings: dict
    inputs: dict
    predictions: pd.DataFrame


def load_unimodal(name: str, cfg: dict | None = None) -> UnimodalRun | None:
    """A finished Phase 3 run, or None when it has not been run yet."""
    folder = run_dir(cfg or load_config(), name)
    if not (folder / "metrics.json").exists():
        return None

    def read(file):
        return json.loads((folder / file).read_text(encoding="utf-8"))

    return UnimodalRun(name, read("metrics.json"), read("settings.json"), read("inputs.json"),
                       pd.read_parquet(folder / "predictions.parquet"))


def _scores(preds: pd.DataFrame, minutes_col: str, score_col: str) -> dict:
    y, y15 = preds["y_dep_delay"], preds["y_dep_del15"]
    return {"MAE (min)": metrics.mae(y, preds[minutes_col]),
            "ROC-AUC": metrics.roc_auc(y15, preds[score_col]),
            "PR-AUC": metrics.pr_auc(y15, preds[score_col]),
            "storm-day MAE (min)": metrics.mae(y, preds[minutes_col],
                                               preds["aux_origin_storm_day"]),
            "flights": len(preds)}


def comparison_table(summer: bool = False, cfg: dict | None = None) -> pd.DataFrame:
    """Constant, XGBoost and every unimodal run on the same flights. summer=True: the summer
    window (XGBoost with and without the weather inputs, and the _summer runs)."""
    cfg = cfg or load_config()
    base = load_run(SUMMER_RUN if summer else MAIN_RUN, cfg)
    ref = base.predictions().set_index("id_flight_key")
    rows = {"Constant (training median / share late)":
            _scores(ref, "pred_constant_delay", "pred_constant_late"),
            "XGBoost, all 82 inputs" + (" (summer backtest)" if summer else ""):
            _scores(ref, "pred_xgb_delay", "pred_xgb_late15")}
    if summer:
        no_weather = load_run(SUMMER_NO_WEATHER_RUN, cfg).predictions()
        rows["XGBoost without weather inputs"] = _scores(no_weather.set_index(
            "id_flight_key").loc[ref.index], "pred_xgb_delay", "pred_xgb_late15")
    for label, name in UNIMODAL_RUNS.items():
        run = load_unimodal(name + ("_summer" if summer else ""), cfg)
        if run is None:
            if not summer or any(k in name for k in ("text", "weather", "radar")):
                rows[label] = {"flights": "not run yet"}
            continue
        preds = run.predictions.set_index("id_flight_key")
        if len(preds) != len(ref) or not preds.index.isin(ref.index).all():
            raise ValueError(f"{run.name} was not scored on the same flights as {base.name}")
        if run.metrics["run"].get("encoder") == "small_cnn_summer":
            label += " (twin trained on 2024-01 -> 2025-05)"
        rows[label] = _scores(preds.loc[ref.index], "pred_delay", "pred_late15")
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "summer window 2025-06 -> 08" if summer else "validation 2026-01 -> 02"
    return table.round({"MAE (min)": 2, "ROC-AUC": 4, "PR-AUC": 4, "storm-day MAE (min)": 2})


def inputs_table(cfg: dict | None = None) -> pd.DataFrame:
    """What each finished validation run sees."""
    rows = []
    for label, name in UNIMODAL_RUNS.items():
        run = load_unimodal(name, cfg)
        if run is None:
            continue
        i = run.inputs
        rows.append({"model": label, "number inputs (incl. flags)": len((i["prep"] or {})
                                                                         .get("numeric", []))
                     + len(i["nan_means_none"]) + len((i["prep"] or {}).get("missing", [])),
                     "category inputs": len((i["prep"] or {}).get("categorical", [])),
                     "slots (masked when missing)": ", ".join(s["slot"] for s in i["slots"])
                     or "-",
                     "share of training flights with each slot": ", ".join(
                         f"{k} {100 * v:.1f} %" for k, v in i["slot_present_share_train"]
                         .items()) or "-",
                     "best epoch": run.settings["best_epoch"],
                     "train time (s)": round(run.metrics["training"]["train_seconds"])})
    return pd.DataFrame(rows).set_index("model")


def compare_two(base_name: str, other_name: str, n_boot: int = N_BOOT,
                cfg: dict | None = None, flights=None) -> dict:
    """Day-block bootstrap of MAE(other) - MAE(base) and ROC-AUC(other) - ROC-AUC(base).

    Same flights, the days of the evaluation window resampled n_boot times with a fixed seed.
    flights: only these flight keys (e.g. one group).
    """
    a, b = (load_unimodal(n, cfg) for n in (base_name, other_name))
    if a is None or b is None:
        raise FileNotFoundError(f"run {base_name if a is None else other_name} not found")
    pa_ = a.predictions.set_index("id_flight_key")
    pb = b.predictions.set_index("id_flight_key")
    if len(pa_) != len(pb) or not pb.index.isin(pa_.index).all():
        raise ValueError(f"{base_name} and {other_name} were not scored on the same flights")
    if flights is not None:
        pa_ = pa_.loc[pa_.index.intersection(pd.Index(flights))]
    pb = pb.loc[pa_.index]
    y, y15 = pa_["y_dep_delay"].to_numpy(), pa_["y_dep_del15"].to_numpy()
    codes, n_days = metrics.day_codes(pa_["id_date"])
    mae_a = metrics.DayBlockMean(np.abs(y - pa_["pred_delay"].to_numpy()), codes, n_days)
    mae_b = metrics.DayBlockMean(np.abs(y - pb["pred_delay"].to_numpy()), codes, n_days)
    auc_a = metrics.DayBlockAUC(y15, pa_["pred_late15"].to_numpy(), codes, n_days)
    auc_b = metrics.DayBlockAUC(y15, pb["pred_late15"].to_numpy(), codes, n_days)

    def diff(drawn):
        return mae_b(drawn) - mae_a(drawn), auc_b(drawn) - auc_a(drawn)

    boot = metrics.day_block_bootstrap(pa_["id_date"], diff, n_boot=n_boot)
    mae_d, auc_d = diff(np.ones(n_days))
    return {"base": base_name, "other": other_name, "flights": len(y), "days": n_days,
            "n_boot": n_boot, "mae_diff": mae_d, "mae_interval": metrics.interval(boot[:, 0]),
            "auc_diff": auc_d, "auc_interval": metrics.interval(boot[:, 1])}


def _difference_row(c: dict) -> dict:
    return {"MAE diff (min)": round(c["mae_diff"], 3),
            "MAE 95 % interval": f"[{c['mae_interval'][0]:+.3f}, {c['mae_interval'][1]:+.3f}]",
            "ROC-AUC diff": round(c["auc_diff"], 4),
            "ROC-AUC 95 % interval": f"[{c['auc_interval'][0]:+.4f}, "
                                     f"{c['auc_interval'][1]:+.4f}]",
            "days": c["days"], "resamples": c["n_boot"]}


def differences_table(pairs, cfg: dict | None = None) -> pd.DataFrame:
    """compare_two for each (base, other) pair on both windows (summer, then validation),
    when the two runs exist."""
    rows = []
    for window, suffix in WINDOWS.items():
        for base, other in pairs:
            label = {"window": window, "other - base": f"{other} - {base}"}
            try:
                c = compare_two(base + suffix, other + suffix, cfg=cfg)
            except FileNotFoundError as missing:
                rows.append({**label, "note": str(missing)})
                continue
            rows.append({**label, **_difference_row(c)})
    return pd.DataFrame(rows).set_index(["window", "other - base"])


def rule_comparisons(cfg: dict | None = None, choices=ENCODER_CHOICES) -> dict:
    """{choice: {'summer': compare_two(default, challenger), 'validation': ...}} for the
    choices of the encoder rule (ENCODER_CHOICES) or of its addendum (ADDENDUM_CHOICES);
    differences = challenger - default."""
    out = {}
    for choice, default, challenger, _, _ in choices:
        out[choice] = {"summer": compare_two(default + SUMMER, challenger + SUMMER, cfg=cfg),
                       "validation": compare_two(default, challenger, cfg=cfg)}
    return out


def rule_table(comparisons: dict, choices=ENCODER_CHOICES) -> pd.DataFrame:
    """The numbers the encoder rule looks at: challenger - default on both windows."""
    rows = []
    for choice, _, _, default, challenger in choices:
        for window, key in (("summer window 2025-06 -> 08", "summer"),
                            ("validation 2026-01 -> 02", "validation")):
            rows.append({"choice": choice, "window": window,
                         "difference": f"{challenger} - {default}",
                         **_difference_row(comparisons[choice][key])})
    return pd.DataFrame(rows).set_index(["choice", "window"])


def encoder_decision(summer: dict, validation: dict) -> bool:
    """True if the challenger replaces the default: the summer-window MAE interval of
    challenger - default is entirely below 0 AND the validation one is not entirely above 0."""
    return summer["mae_interval"][1] < 0 and not validation["mae_interval"][0] > 0


def apply_encoder_rule(comparisons: dict, rule_text: str, choices=ENCODER_CHOICES) -> str:
    """The conclusion of the encoder rule (or of its addendum: choices=ADDENDUM_CHOICES),
    applied by code to rule_comparisons(). Stops if the written rule does not name the same
    metric, windows, conditions and candidates as the code."""
    words = rule_text.lower()
    needed = ["mae", "summer", "validation", "entirely below 0", "not entirely above 0"]
    needed += [CHALLENGER_WORDS[c] for *_, c in choices if c in CHALLENGER_WORDS]
    missing = [w for w in needed if w not in words]
    if missing:
        raise ValueError(f"the encoder rule in docs/learning_log.md does not say {missing}: "
                         "update the code to the written rule first")
    lines = []
    for choice, _, _, default, challenger in choices:
        summer, valid = comparisons[choice]["summer"], comparisons[choice]["validation"]
        s_low, s_high = summer["mae_interval"]
        v_low, v_high = valid["mae_interval"]
        below = s_high < 0
        harm = v_low > 0
        winner = challenger if encoder_decision(summer, valid) else default
        lines += [
            f"{choice}: MAE({challenger}) - MAE({default})",
            f"  summer window: {summer['mae_diff']:+.3f} min, 95 % interval [{s_low:+.3f}, "
            f"{s_high:+.3f}] ({summer['days']} days) -> "
            + ("entirely below 0" if below else "not entirely below 0"),
            f"  validation:    {valid['mae_diff']:+.3f} min, 95 % interval [{v_low:+.3f}, "
            f"{v_high:+.3f}] ({valid['days']} days) -> "
            + ("entirely above 0 (harm)" if harm else "not entirely above 0 (no harm)"),
            f"  ROC-AUC differences (reported, not part of the rule): summer "
            f"{summer['auc_diff']:+.4f} [{summer['auc_interval'][0]:+.4f}, "
            f"{summer['auc_interval'][1]:+.4f}], validation {valid['auc_diff']:+.4f} "
            f"[{valid['auc_interval'][0]:+.4f}, {valid['auc_interval'][1]:+.4f}]",
            f"  Rule: -> {winner}" + (f" replaces {default}." if winner == challenger
                                      else f" stays ({challenger} does not replace it)."),
            ""]
    return "\n".join(lines).rstrip()


def image_encoder_used(comparisons: dict, rule_text: str,
                       choices=IMAGE_CHALLENGERS) -> str:
    """Addendum 2: the image encoder of the fusion. A challenger passes when it would replace
    ResNet18 under the rule (encoder_decision); if several pass, the one with the lowest
    summer-window MAE is used (= the most negative summer difference: same default, same
    flights); if none passes, ResNet18 stays. `comparisons` must hold every choice."""
    if "lowest summer" not in rule_text.lower():
        raise ValueError("the encoder rule in docs/learning_log.md does not say how to pick "
                         "among several passing challengers ('lowest summer'): update the code "
                         "to the written rule first")
    default = {d for _, _, _, d, _ in choices}
    if len(default) != 1:
        raise ValueError("the image challengers must share one default")
    default = default.pop()
    passed = sorted((comparisons[choice]["summer"]["mae_diff"], label)
                    for choice, _, _, _, label in choices
                    if encoder_decision(comparisons[choice]["summer"],
                                        comparisons[choice]["validation"]))
    names = ", ".join(label for *_, label in choices)
    if not passed:
        return (f"Image encoder used in the fusion: {default} (none of {names} passes the "
                "rule).")
    diff, best = passed[0]
    return (f"Image encoder used in the fusion: {best} ({len(passed)} of {len(choices)} "
            f"challengers pass: {', '.join(label for _, label in passed)}; lowest summer MAE, "
            f"{diff:+.3f} min vs {default}).")


def no_weather_lookup_table(cfg: dict | None = None, m: float = rules.LOOKUP_M
                            ) -> pd.DataFrame:
    """Evidence for the raw-text caveat (read-only, no model): the training late rate and median
    delay per origin + destination + local hour (and per origin + local hour), smoothed toward
    the overall values with m pseudo-flights (rules.fit_lookup), scored on the validation
    flights next to the constant. No weather at all: only where and when."""
    cfg = cfg or load_config()
    columns = ["x_origin", "x_dest", "x_dep_hour_local", "y_dep_delay", "y_dep_del15"]
    train_months = data.split_months(cfg, "train")
    valid_months = data.split_months(cfg, "validation")
    train = data.read_label_ok(cfg, train_months[0], train_months[-1], columns)
    valid = data.read_label_ok(cfg, valid_months[0], valid_months[-1], columns)
    y, y15 = valid["y_dep_delay"].to_numpy(), valid["y_dep_del15"].to_numpy()
    rows = {"Constant (training median / share late)": {
        "MAE (min)": metrics.mae(y, np.full(len(y), rules.constant_delay(train["y_dep_delay"]))),
        "ROC-AUC": 0.5, "PR-AUC": metrics.pr_auc(y15, np.full(len(y), 0.5)),
        "groups in training": 1, "validation flights in a training group (%)": 100.0}}
    for label, keys in LOOKUP_KEYS.items():
        lookup = rules.fit_lookup(train, keys, m)
        minutes, rate = rules.predict_lookup(lookup, valid)
        seen = valid[keys].merge(lookup["table"][keys].assign(seen=True), on=keys, how="left")
        rows[f"No-weather lookup: {label} (m = {m:g})"] = {
            "MAE (min)": metrics.mae(y, minutes), "ROC-AUC": metrics.roc_auc(y15, rate),
            "PR-AUC": metrics.pr_auc(y15, rate), "groups in training": len(lookup["table"]),
            "validation flights in a training group (%)":
                100 * float(seen["seen"].notna().mean())}
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = f"validation 2026-01 -> 02 ({len(valid):,} flights)"
    return table.round({"MAE (min)": 2, "ROC-AUC": 4, "PR-AUC": 4,
                        "validation flights in a training group (%)": 1})


# ---- step 3.4: rotation ------------------------------------------------------------------------

ROTATION_RUNS = {"Rotation reference: Gold rotation numbers (x_prev_*, x_chain_*, buffer)":
                 "p3_rotation_numbers",
                 "Rotation: GRU over the earlier legs of the chain": "p3_rotation_gru"}
ROTATION_GROUPS = ("0 earlier legs", "1 earlier leg", "2 or more earlier legs")


def _rotation_predictions(cfg: dict) -> dict[str, pd.DataFrame]:
    """{label: predictions indexed by flight, columns pred_delay / pred_late15 + labels} for
    constant, XGBoost, the tabular MLP and the two rotation runs, on the same flights."""
    base = load_run(MAIN_RUN, cfg).predictions().set_index("id_flight_key")
    out = {"Constant (training median / share late)":
           base.rename(columns={"pred_constant_delay": "pred_delay",
                                "pred_constant_late": "pred_late15"}),
           "XGBoost, all 82 inputs": base.rename(columns={"pred_xgb_delay": "pred_delay",
                                                           "pred_xgb_late15": "pred_late15"})}
    for label, name in {"Tabular MLP (82 inputs)": "p3_tabular_mlp", **ROTATION_RUNS}.items():
        run = load_unimodal(name, cfg)
        if run is None:
            continue
        preds = run.predictions.set_index("id_flight_key")
        if len(preds) != len(base) or not preds.index.isin(base.index).all():
            raise ValueError(f"{name} was not scored on the same flights as {MAIN_RUN}")
        out[label] = preds.loc[base.index]
    return out


def earlier_legs_of(flight_keys, cfg: dict) -> pd.Series:
    """Number of earlier legs in the current chain (no cap) of the validation flights, from
    rotation_legs.parquet (a flight without a row has 0)."""
    from src.models import rotation

    legs = rotation.read_legs(cfg, data.split_months(cfg, "validation"),
                              ["id_flight_key", "n_earlier"])
    n = legs.groupby("id_flight_key")["n_earlier"].first()
    return n.reindex(pd.Index(flight_keys)).fillna(0).astype(int)


def rotation_group(n_earlier: pd.Series) -> pd.Series:
    return pd.Series(np.select([n_earlier.eq(0), n_earlier.eq(1)], ROTATION_GROUPS[:2],
                               ROTATION_GROUPS[2]), index=n_earlier.index)


def rotation_table(cfg: dict | None = None) -> pd.DataFrame:
    """Validation scores of the rotation runs next to constant, XGBoost and the tabular MLP
    (same flights), with how each rotation model was trained."""
    cfg = cfg or load_config()
    rows = {}
    for label, preds in _rotation_predictions(cfg).items():
        y = preds["y_dep_delay"]
        rows[label] = {**_scores(preds, "pred_delay", "pred_late15"),
                       "MAE late flights (min)": metrics.mae(y, preds["pred_delay"],
                                                             preds["y_dep_del15"].eq(1))}
        name = ROTATION_RUNS.get(label) or ("p3_tabular_mlp" if "MLP" in label else None)
        run = load_unimodal(name, cfg) if name else None
        if run is not None:
            rows[label]["best epoch"] = run.settings["best_epoch"]
            rows[label]["train time (s)"] = round(run.metrics["training"]["train_seconds"])
    table = pd.DataFrame.from_dict(rows, orient="index")
    table.index.name = "validation 2026-01 -> 02"
    return table.round({"MAE (min)": 2, "MAE late flights (min)": 2, "ROC-AUC": 4,
                        "PR-AUC": 4, "storm-day MAE (min)": 2})


def rotation_groups_table(cfg: dict | None = None) -> pd.DataFrame:
    """The same models on the flights with 0 / 1 / 2+ earlier legs in their current chain."""
    cfg = cfg or load_config()
    predictions = _rotation_predictions(cfg)
    first = next(iter(predictions.values()))
    group = rotation_group(earlier_legs_of(first.index, cfg))
    rows = []
    for name in ROTATION_GROUPS:
        keys = group.index[group.eq(name)]
        for label, preds in predictions.items():
            part = preds.loc[keys]
            rows.append({"flights in": name, "model": label, "flights": len(part),
                         "late %": round(100 * part["y_dep_del15"].astype("float64").mean(), 1),
                         "MAE (min)": round(metrics.mae(part["y_dep_delay"],
                                                        part["pred_delay"]), 2),
                         "ROC-AUC": round(metrics.roc_auc(part["y_dep_del15"],
                                                          part["pred_late15"]), 4)})
    return pd.DataFrame(rows).set_index(["flights in", "model"])


def rotation_difference_table(cfg: dict | None = None) -> pd.DataFrame:
    """GRU - reference on all validation flights and per group, with the day-block bootstrap
    (reported, not a decision)."""
    cfg = cfg or load_config()
    base, other = ROTATION_RUNS.values()
    run = load_unimodal(base, cfg)
    group = rotation_group(earlier_legs_of(run.predictions["id_flight_key"], cfg))
    rows = [{"flights in": "all validation flights",
             **_difference_row(compare_two(base, other, cfg=cfg))}]
    for name in ROTATION_GROUPS:
        c = compare_two(base, other, cfg=cfg, flights=group.index[group.eq(name)])
        rows.append({"flights in": name, "flights": c["flights"], **_difference_row(c)})
    table = pd.DataFrame(rows).set_index("flights in")
    table.index.name = f"{other} - {base}"
    return table


def rotation_parity_table(cfg: dict | None = None) -> pd.DataFrame:
    """The checks of the sequence build against Gold (rotation_legs_log.json): counts over the
    training months, the validation months and all months; every mismatch must be 0."""
    from src.models import rotation

    cfg = cfg or load_config()
    log = json.loads(rotation.log_file(cfg).read_text(encoding="utf-8"))
    valid = set(data.split_months(cfg, "validation"))
    keys = ["label_ok_flights", "flights_with_legs", "legs", "flights_capped",
            *rotation.MISMATCH_KEYS]
    parts = {"training months": [m for m in log["per_month"] if m["month"] not in valid],
             "validation months": [m for m in log["per_month"] if m["month"] in valid]}
    table = pd.DataFrame({name: {k: sum(m[k] for m in months) for k in keys}
                          for name, months in parts.items()})
    table["all months"] = table.sum(axis=1)
    table.index.name = f"check (max {log['max_legs']} legs, chain threshold {log['chain_hours']} h)"
    return table


def curves_chart(cfg: dict | None = None):
    """Validation loss per epoch of every finished validation run (best epoch marked)."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for label, name in UNIMODAL_RUNS.items():
        run = load_unimodal(name, cfg)
        if run is None:
            continue
        hist = pd.DataFrame(run.settings["history"])
        line = ax.plot(hist["epoch"], hist["valid_loss"], marker="o", markersize=3,
                       label=label)[0]
        best = run.settings["best_epoch"]
        ax.scatter([best], hist.loc[hist["epoch"].eq(best), "valid_loss"], s=80,
                   facecolors="none", edgecolors=line.get_color())
    ax.set_xlabel("epoch")
    ax.set_ylabel("validation loss (L1 / constant MAE + BCE)")
    ax.set_title("Training curves on validation (circle = weights kept)")
    ax.legend(fontsize=7)
    fig.tight_layout()
    plt.close(fig)
    return fig


def weather_days_table(cfg: dict | None = None) -> pd.DataFrame:
    """MAE and ROC-AUC on origin storm days vs clear days, for every finished validation run
    and XGBoost (from the saved group metrics)."""
    cfg = cfg or load_config()
    rows = []
    xgb = load_run(MAIN_RUN, cfg).metrics["groups"]["xgboost"]
    sources = [("XGBoost, all 82 inputs", xgb)]
    for label, name in UNIMODAL_RUNS.items():
        run = load_unimodal(name, cfg)
        if run is not None:
            sources.append((label, run.metrics["groups"]))
    for label, groups in sources:
        for g in groups:
            if g["grouping"] == "origin_weather":
                rows.append({"model": label, "origin": g["group"], "flights": g["rows"],
                             "late %": round(100 * g["late_share"], 1),
                             "MAE (min)": round(g["mae"], 2),
                             "ROC-AUC": round(g["roc_auc"], 4)})
    return pd.DataFrame(rows).set_index(["model", "origin"])


def present_chart(cfg: dict | None = None):
    """Share of training flights with each text / radar slot present (the rest is masked)."""
    shares = {}
    for name in ("p3_text_raw", "p3_radar_resnet18"):
        run = load_unimodal(name, cfg)
        if run is not None:
            shares.update(run.inputs["slot_present_share_train"])
    fig, ax = plt.subplots(figsize=(7, 3))
    if shares:
        ax.barh(list(shares), [100 * v for v in shares.values()],
                color=SPLIT_COLORS["train"])
        ax.set_xlim(0, 100)
    ax.set_xlabel("% of training flights with the slot present")
    ax.set_title("Masked slots: no TAF station / no report / a radar frame not ok")
    fig.tight_layout()
    plt.close(fig)
    return fig
