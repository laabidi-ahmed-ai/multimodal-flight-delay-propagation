"""Which groups of facts move the chance of 15+ minutes late most, over the validation flights.

    python -m src.explain.global_view              a fixed 10 % of the flights, about 1 minute
    python -m src.explain.global_view --share 1    every flight, 4 to 11 minutes

Prints every number of docs/results.md section 21 and writes nothing:
1. the mean absolute contribution of each group of src/explain/reasons.py, next to the permutation
   importance saved by the training run (section 6), added up over the inputs of the group;
2. how often the two halves of the production average see a different risk, from their saved
   predictions: the reasons explain XGBoost only;
3. where the flights without a radar image of their destination go.

The two measures answer different questions. A contribution says how far a group moves the
predictions. Permutation importance says how much worse the ranking gets without it: a group can
move the predictions and help little.

Validation only (January-February 2026): the test months are never read.
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import xgboost as xgb

from src.explain import reasons
from src.ingest.utils import load_config
from src.models import boosting, data, production
from src.models.tracking import run_dir
from src.transform import load

SHARE = 0.1                 # part of the validation flights explained by default


def group_table(totals: pd.DataFrame, auc_drop: pd.Series) -> pd.DataFrame:
    """One line per group, strongest first. `totals` = reasons.group_totals of many flights,
    `auc_drop` = the ROC-AUC lost when each input is shuffled ({input: drop})."""
    size = totals.abs()
    strongest = size.idxmax(axis=1).value_counts(normalize=True)
    out = pd.DataFrame({
        "inputs": auc_drop.groupby(reasons.GROUP_OF).size(),
        "mean |contribution|": size.mean(),
        "standard error": size.std() / np.sqrt(len(size)),
        "strongest for % of flights": 100 * strongest.reindex(size.columns, fill_value=0.0),
        "ROC-AUC drop": auc_drop.groupby(reasons.GROUP_OF).sum()})
    return out.sort_values("mean |contribution|", ascending=False)


def agreement(xgboost: np.ndarray, fusion: np.ndarray, alert: float) -> dict[str, float]:
    """How close the two chances of the same flights are. `alert` = the threshold of the
    average."""
    apart = np.abs(xgboost - fusion) > reasons.MODELS_APART
    alerts = (xgboost + fusion) / 2 >= alert
    return {"flights": len(xgboost),
            "correlation of the two chances": float(np.corrcoef(xgboost, fusion)[0, 1]),
            f"% of flights more than {reasons.MODELS_APART} apart": 100 * apart.mean(),
            "alerts of the average": int(alerts.sum()),
            f"% of these alerts more than {reasons.MODELS_APART} apart": 100 * apart[alerts].mean(),
            "% of these alerts that XGBoost alone gives too": 100 * (xgboost[alerts] >= alert
                                                                      ).mean()}


def without_radar(rows: pd.DataFrame) -> tuple[int, float, list[str]]:
    """(flights without any radar image of the destination, % of them that go to an airport outside
    the radar composite, these airports with the most flights first)."""
    blind = rows[rows["x_d_radar_n_frames"].eq(0)]
    outside = blind.loc[blind["aux_d_radar_status_lag0"].eq(load.CROP_OUTSIDE), "x_dest"]
    return len(blind), 100 * len(outside) / len(blind), outside.astype(str).value_counts(
        ).index.tolist()


def explain_sample(cfg: dict, share: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series]:
    """(rows, group totals, ROC-AUC drops) of a fixed random sample of the validation flights."""
    folder = run_dir(cfg, production.XGB_RUN)
    inputs = json.loads((folder / "inputs.json").read_text(encoding="utf-8"))
    names = inputs["features_per_model"]["late15"]
    rows = data.load_split("validation", cfg)
    rows = rows.iloc[data.sample_index(len(rows), share, boosting.SEED)]
    rows = data.apply_categories(rows, inputs["categories"])
    model = xgb.Booster(model_file=str(folder / "models" / "late15.ubj"))
    importance = pd.read_csv(folder / "importance.csv").set_index("feature")["auc_drop"]
    return rows, reasons.group_totals(reasons.contributions(model, rows[names])), importance[names]


def share_of_flights(text: str) -> float:
    """The value of --share. Outside 0 to 1, argparse stops with this message."""
    share = float(text)
    if not 0 < share <= 1:
        raise argparse.ArgumentTypeError(f"{text} is not above 0 and at most 1 (0.1 = 10 %)")
    return share


def main() -> None:
    parser = argparse.ArgumentParser(description="What moves the chance of 15+ minutes late, over "
                                                 "the validation flights.")
    parser.add_argument("--share", type=share_of_flights, default=SHARE,
                        help="part of the validation flights to explain, above 0 and at most 1 "
                             "(default: %(default)s)")
    share = parser.parse_args().share
    cfg = load_config()
    rows, totals, auc_drop = explain_sample(cfg, share)
    print(f"{len(rows):,} validation flights on {rows['id_date'].nunique()} days (seed "
          f"{boosting.SEED}), {len(auc_drop)} inputs\n")
    print(group_table(totals, auc_drop).round(4).to_string())
    storm = rows["x_o_taf_ts"].eq(1) | rows["x_o_metar_ts_weather"].eq(1)
    weather = totals["weather and radar at the origin"]
    print("\nWeather and radar at the origin, mean contribution: "
          f"{weather[storm].mean():+.2f} with a thunderstorm reported or forecast there "
          f"({storm.sum():,} flights), {weather[~storm].mean():+.2f} without\n")
    xgboost = production.model_frame(cfg, "xgboost")
    fusion = production.aligned(xgboost, production.model_frame(cfg, production.FUSION_RUN))
    alert = production.read_freeze(cfg)["production"]["thresholds"]["best_f1"]
    print(f"alert threshold of the average: {alert:.3f}")
    for name, value in agreement(xgboost["pred_late15"].to_numpy("float64"),
                                 fusion["pred_late15"].to_numpy("float64"), alert).items():
        print(f"{name}: {value:,.3f}" if isinstance(value, float) else f"{name}: {value:,}")
    months = data.split_months(cfg, "validation")
    flights, percent, airports = without_radar(data.read_label_ok(cfg, months[0], months[-1], [
        "x_dest", "x_d_radar_n_frames", "aux_d_radar_status_lag0"]))
    print(f"\nWithout any radar image of the destination: {flights:,} flights, {percent:.1f} % of "
          f"them to {len(airports)} airports outside the radar composite ({', '.join(airports)})")


if __name__ == "__main__":
    main()
