"""The chain-threshold check promised in docs/project_plan.md section 23: 4 h vs 24 h.

Two training runs that differ ONLY by the chain threshold used to build Gold:
- 4 h  = main_2024_2025 (the real Gold, <data_dir>/gold/);
- 24 h = main_chain_24h (the Gold copy <data_dir>/gold_variants/chain_24h/, built with
  build_gold --chain-hours 24 --gold-dir chain_24h), same training months, same validation
  days, the XGBoost settings of main_2024_2025 (--settings-from), early stopping on validation.

Usage (from the repo root, inside the venv, once both runs exist):
    python -m src.models.chain_check

Prints, in this order, and saves <results_dir>/chain_check_4h_vs_24h/comparison.json:
0. the decision rule, read from docs/learning_log.md BEFORE any result (stops without it);
1. Gold copy vs real Gold: rows and label_ok per split (build logs only: no test row is read),
   the flight keys of the validation label_ok rows, and the real Gold unchanged since 4 h run;
2. what the threshold changes in the inputs (train and validation label_ok rows);
3. own delay on the same validation flights: MAE, MAE on late flights, ROC-AUC, PR-AUC, ECE,
   trees; the differences 24 h - 4 h with their day-block intervals; the rule applied;
4. morning flights (local departure before 09:00, where overnight links matter most);
5. next leg, only on the validation flights with next_label_ok in BOTH Golds (the threshold
   also changes which next legs are valid labels);
6. the top 10 inputs by permutation importance (chance model) of the 24 h run, with the 4 h
   ranks next to them.
Nothing is trained here; config.yaml is not changed (the threshold stays 4 h).
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import pandas as pd

from src.ingest.utils import load_config
from src.models import data, metrics, report
from src.models.tracking import results_dir
from src.models.train_baselines import to_json
from src.transform.gold import gold_folder_label, gold_root

BASE_RUN, OTHER_RUN, OTHER_GOLD = "main_2024_2025", "main_chain_24h", "chain_24h"
LABELS = ("4 h", "24 h")                       # (base, other) as written in every table
RULE_TOPIC = "4 h vs 24 h"
OUT_NAME = "chain_check_4h_vs_24h"
MORNING_BEFORE_HOUR = 9                         # local departure before 09:00
INPUT_COLUMNS = ["id_split", "x_has_prev", "x_prev_status", "x_buffer_min", "next_label_ok",
                 "x_chain_leg_number"]


def say(text: str = "") -> None:
    print(text, flush=True)


# ---- 1. the Gold copy has the same flights and labels as the real Gold ---------------------------

def read_logs(cfg: dict, variant: str | None) -> dict[str, dict]:
    """{month: build log} of a Gold folder (logs only: counts, never a row)."""
    folder = gold_root(cfg, variant) / "_logs"
    return {m: json.loads((folder / f"gold_{m.replace('-', '_')}.json")
                          .read_text(encoding="utf-8"))
            for m in data.gold_months_on_disk(cfg, variant)}


def per_split(logs: dict[str, dict]) -> pd.DataFrame:
    """Rows and label_ok per split, summed over the month logs."""
    rows = []
    for log in logs.values():
        (split, n), = log["split"].items()              # one split per month (checked)
        rows.append({"split": split, "rows": n, "label_ok": log["label_ok"]})
    return pd.DataFrame(rows).groupby("split")[["rows", "label_ok"]].sum()


def gold_copy_check(cfg: dict, variant: str, base_sha: str) -> dict:
    """Same months, same rows and label_ok per month, same validation label_ok flight keys;
    the copy was built with ONE threshold and the config margins; the real Gold is still the
    one the 4 h run read (same SHA-256)."""
    real_logs, copy_logs = read_logs(cfg, None), read_logs(cfg, variant)
    if list(real_logs) != list(copy_logs):
        raise ValueError(f"months differ: real {list(real_logs)} vs copy {list(copy_logs)}")
    for month, real in real_logs.items():
        copy = copy_logs[month]
        same = (real["split"], real["rows_out"], real["label_ok"]) == \
            (copy["split"], copy["rows_out"], copy["label_ok"])
        if not same:
            raise ValueError(f"{month}: rows / label_ok differ between the real Gold and "
                             f"{gold_folder_label(variant)}")
        if copy["margins"] != cfg["availability_margin_minutes"]:
            raise ValueError(f"{month}: the copy was built with other margins")
    hours = data.gold_chain_hours(cfg, variant)          # raises if the folder mixes values
    keys = {}
    for name, v in (("real", None), ("copy", variant)):
        months = data.split_months(cfg, "validation")
        keys[name] = data.read_label_ok(cfg, months[0], months[-1], ["id_flight_key"],
                                        variant=v)["id_flight_key"]
    same_keys = (len(keys["real"]) == len(keys["copy"])
                 and set(keys["real"]) == set(keys["copy"]))
    if not same_keys:
        raise ValueError("the validation label_ok flight keys differ between the two Golds")
    real_now = data.gold_version(cfg)["gold_sha256"]
    table = per_split(real_logs).join(per_split(copy_logs), lsuffix=" (4 h)",
                                      rsuffix=" (24 h)").loc[list(data.SPLITS)]
    return {"per_split": table, "months": len(real_logs), "copy_chain_hours": hours,
            "real_chain_hours": data.gold_chain_hours(cfg),
            "validation_keys_identical": same_keys, "validation_label_ok": len(keys["real"]),
            "real_gold_sha_now": real_now, "real_gold_sha_of_4h_run": base_sha,
            "real_gold_unchanged": real_now == base_sha}


# ---- 2. what the threshold changes in the inputs -------------------------------------------------

def input_summary(rows: pd.DataFrame) -> dict:
    """Valid previous link, previous-leg status mix, ground time, next-leg labels, chain."""
    status = rows["x_prev_status"].astype("str").value_counts(normalize=True) * 100
    buffer = rows["x_buffer_min"]
    return {"rows": len(rows), "valid previous link %": 100 * float(rows["x_has_prev"].mean()),
            **{f"status: {k} %": float(v) for k, v in status.sort_index().items()},
            "x_buffer_min median": float(buffer.median()),
            "x_buffer_min missing %": 100 * float(buffer.isna().mean()),
            "x_chain_leg_number mean": float(rows["x_chain_leg_number"].mean()),
            "next_label_ok": int(rows["next_label_ok"].sum()),
            "next_label_ok %": 100 * float(rows["next_label_ok"].mean())}


def input_changes(cfg: dict, variant: str) -> pd.DataFrame:
    """input_summary of the train and validation label_ok rows, 4 h (real) vs 24 h (copy)."""
    out = {}
    for label, v in zip(LABELS, (None, variant), strict=True):
        for split in ("train", "validation"):
            months = data.split_months(cfg, split)
            rows = data.read_label_ok(cfg, months[0], months[-1], INPUT_COLUMNS, variant=v)
            out[(split, label)] = input_summary(rows[rows["id_split"].eq(split)])
    return pd.DataFrame(out)


# ---- 3. own delay, same validation flights -------------------------------------------------------

def scores_table(base: report.Run, other: report.Run) -> pd.DataFrame:
    rows = {}
    for label, run in zip(LABELS, (base, other), strict=True):
        m, full = run.metrics["models"]["xgboost"], run.metrics["full_runs"]
        rows[label] = {"flights": run.metrics["rows"]["evaluate"], "MAE (min)": m["mae"],
                       "MAE late flights (min)": m["mae_late"], "ROC-AUC": m["roc_auc"],
                       "PR-AUC": m["pr_auc"], "ECE": m["ece"],
                       "trees (minutes model)": full["delay"]["n_trees"],
                       "trees (chance model)": full["late15"]["n_trees"]}
    return pd.DataFrame(rows).T


def same_labels(base: report.Run, other: report.Run) -> None:
    """Same flights scored, with the same own-delay labels (the threshold never changes them)."""
    a = base.predictions().set_index("id_flight_key")
    b = other.predictions().set_index("id_flight_key").loc[a.index]
    if not np.array_equal(a["y_dep_delay"].to_numpy(), b["y_dep_delay"].to_numpy()):
        raise ValueError("the own-delay labels differ between the two runs")


# ---- 4. morning flights --------------------------------------------------------------------------

def morning_table(cfg: dict, base: report.Run, other: report.Run) -> pd.DataFrame:
    """MAE and ROC-AUC on the validation flights leaving before 09:00 local time (and the
    others, for contrast). Local hour from the real Gold (the threshold does not change it)."""
    months = data.split_months(cfg, "validation")
    hours = data.read_label_ok(cfg, months[0], months[-1], ["id_flight_key", "x_dep_hour_local"])
    hour_of = hours.set_index("id_flight_key")["x_dep_hour_local"]
    rows = []
    for label, run in zip(LABELS, (base, other), strict=True):
        p = run.predictions()
        morning = p["id_flight_key"].map(hour_of).lt(MORNING_BEFORE_HOUR).to_numpy()
        for part, mask in (("before 09:00", morning), ("09:00 and later", ~morning)):
            sub = p[mask]
            rows.append({"departure (local)": part, "chain threshold": label,
                         "flights": len(sub), "late %": 100 * float(sub["y_dep_del15"].mean()),
                         "MAE (min)": metrics.mae(sub["y_dep_delay"], sub["pred_xgb_delay"]),
                         "ROC-AUC": metrics.roc_auc(sub["y_dep_del15"],
                                                    sub["pred_xgb_late15"])})
    return pd.DataFrame(rows).set_index(["departure (local)", "chain threshold"])


# ---- 5. next leg ---------------------------------------------------------------------------------

def next_leg_table(base: report.Run, other: report.Run) -> dict:
    """Next-leg MAE on the validation flights with next_label_ok in both Golds (same next leg,
    same label: checked), and each run's own population for context."""
    a = pd.read_parquet(base.file("next_predictions.parquet"))
    b = pd.read_parquet(other.file("next_predictions.parquet"))
    both = a.merge(b, on="id_flight_key", suffixes=("_4h", "_24h"))
    if not np.allclose(both["y_next_dep_delay_4h"], both["y_next_dep_delay_24h"]):
        raise ValueError("a next-leg label differs on a flight valid in both Golds")
    y = both["y_next_dep_delay_4h"]
    own = {label: run.metrics["next_leg"]["xgboost"]
           for label, run in zip(LABELS, (base, other), strict=True)}
    table = pd.DataFrame({
        label: {"next-leg labels (own population)": own[label]["rows"],
                "MAE own population (min)": own[label]["mae"],
                "flights valid in both Golds": len(both),
                "MAE on those flights (min)": metrics.mae(y, both[f"pred_next_xgb_{suffix}"]),
                "trees (next-leg model)": run.metrics["full_runs"]["next_delay"]["n_trees"]}
        for label, suffix, run in zip(LABELS, ("4h", "24h"), (base, other), strict=True)}).T
    return {"table": table, "only_4h": int((~a["id_flight_key"].isin(b["id_flight_key"])).sum()),
            "only_24h": int((~b["id_flight_key"].isin(a["id_flight_key"])).sum())}


# ---- 6. top inputs -------------------------------------------------------------------------------

def top_inputs(base: report.Run, other: report.Run, top: int = 10) -> pd.DataFrame:
    """Top inputs of the 24 h chance model by permutation importance, with the 4 h ranks."""
    ranks = {}
    for label, run in zip(LABELS, (base, other), strict=True):
        # inputs of the minutes model only (x_dest: removed from the chance model C8) have no
        # chance-model drop in the main run's table
        table = pd.read_csv(run.file("importance.csv")).dropna(subset=["auc_drop"])
        table["rank"] = table["auc_drop"].rank(ascending=False, method="min").astype(int)
        ranks[label] = table.set_index("feature")[["auc_drop", "rank"]]
    other_top = ranks["24 h"].sort_values("auc_drop", ascending=False).head(top)
    out = pd.DataFrame({"meaning": other_top.index.map(report.plain_name),
                        "ROC-AUC drop (24 h)": other_top["auc_drop"],
                        "rank (24 h)": other_top["rank"],
                        "ROC-AUC drop (4 h)": ranks["4 h"]["auc_drop"].reindex(other_top.index),
                        "rank (4 h)": ranks["4 h"]["rank"].reindex(other_top.index)})
    out.index.name = "input"
    return out


# ---- the whole check -----------------------------------------------------------------------------

def run_check(cfg: dict, base_name: str = BASE_RUN, other_name: str = OTHER_RUN,
              variant: str = OTHER_GOLD) -> dict:
    rule = report.decision_rule(topic=RULE_TOPIC)    # RuleMissing: stops before any result
    say("0. Decision rule (docs/learning_log.md, written before this run):")
    say(rule)
    base, other = report.load_run(base_name, cfg), report.load_run(other_name, cfg)
    if other.metrics["gold"].get("gold_dir") != gold_folder_label(variant):
        raise ValueError(f"{other_name} did not read {gold_folder_label(variant)}")
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 20)

    gold_check = gold_copy_check(cfg, variant, base.metrics["gold"]["gold_sha256"])
    say(f"\n1. Gold copy vs real Gold ({gold_check['months']} months; chain threshold real "
        f"{gold_check['real_chain_hours']} h, copy {gold_check['copy_chain_hours']} h)")
    say(gold_check["per_split"].to_string())
    say(f"validation label_ok flight keys identical: {gold_check['validation_keys_identical']} "
        f"({gold_check['validation_label_ok']:,}); real Gold unchanged since the 4 h run "
        f"(SHA-256 {gold_check['real_gold_sha_now']}): {gold_check['real_gold_unchanged']}")

    changes = input_changes(cfg, variant)
    say("\n2. What the threshold changes in the inputs (label_ok rows)")
    say(changes.round(2).to_string())

    same_labels(base, other)
    comparison = report.compare_runs(base, other, LABELS)
    scores = scores_table(base, other)
    say(f"\n3. Own delay, the same {comparison['flights']:,} validation flights "
        f"({comparison['days']} days)")
    say(scores.round({"MAE (min)": 2, "MAE late flights (min)": 2, "ROC-AUC": 4, "PR-AUC": 4,
                      "ECE": 4}).to_string())
    decision = report.rule_lines(
        comparison, rule, LABELS,
        if_below="24 h replaces 4 h (not applied yet: it needs the real Gold rebuilt and "
                 "step 2.4 retrained, a separate decision).",
        otherwise="4 h stays.")
    say(decision)

    morning = morning_table(cfg, base, other)
    say("\n4. Morning flights (local departure before 09:00)")
    say(morning.round({"late %": 1, "MAE (min)": 2, "ROC-AUC": 4}).to_string())

    next_leg = next_leg_table(base, other)
    say(f"\n5. Next leg (labels only in the 4 h Gold: {next_leg['only_4h']:,}, only in the "
        f"24 h Gold: {next_leg['only_24h']:,})")
    say(next_leg["table"].round(2).to_string())

    top = top_inputs(base, other)
    say("\n6. Top 10 inputs of the 24 h chance model (permutation importance on validation)")
    say(top.round(4).to_string())

    result = {"rule": rule, "decision": decision, "base_run": base_name,
              "other_run": other_name, "other_gold": gold_folder_label(variant),
              "gold_check": gold_check, "input_changes": changes.reset_index(),
              "scores": scores.reset_index(), "comparison": comparison,
              "morning": morning.reset_index(), "next_leg": next_leg["table"].reset_index(),
              "next_leg_only_4h": next_leg["only_4h"], "next_leg_only_24h": next_leg["only_24h"],
              "top_inputs": top.reset_index(),
              "other_run_timing": other.metrics.get("timing"),
              "other_run_memory": other.metrics.get("memory")}
    folder = results_dir(cfg) / OUT_NAME
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "comparison.json").write_text(json.dumps(to_json(result), indent=2, default=str),
                                            encoding="utf-8")
    say(f"\nsaved {folder / 'comparison.json'}")
    return result


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Chain threshold check: 4 h vs 24 h on validation.")
    p.add_argument("--base", default=BASE_RUN, help="run on the real Gold (4 h)")
    p.add_argument("--other", default=OTHER_RUN, help="run on the Gold copy (24 h)")
    p.add_argument("--gold-dir", default=OTHER_GOLD, metavar="NAME",
                   help="Gold copy read by --other (data_dir/gold_variants/NAME/)")
    return p.parse_args(argv)


def main(argv=None) -> None:
    sys.stdout.reconfigure(errors="replace")    # the rule text has '−' and '·' (cp1252 console)
    args = parse_args(argv)
    try:
        run_check(load_config(), args.base, args.other, args.gold_dir)
    except report.RuleMissing as err:
        raise SystemExit(f"STOP: {err}") from None


if __name__ == "__main__":
    main()
