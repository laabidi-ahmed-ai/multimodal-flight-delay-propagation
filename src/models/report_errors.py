"""Tables and charts of notebook 07: where does the model fail? (Phase 4 part 4, test months).

Reads, never writes:
- the saved test predictions of the frozen models (<results_dir>/<run>/test/, written once by
  src/models/test_scoring.py) and, for the radar comparison with winter, their saved validation
  predictions;
- <results_dir>/phase4_test_flights.parquet (storm day and radar gap of every test flight);
- the production model's thresholds from the freeze (<results_dir>/phase4_freeze.json);
- the Gold rows of the test months: a few inputs (local hour, buffer, previous leg, delay known
  at T_pred, origin radar at T_pred), the labels and analysis-only columns (BTS cause columns,
  aircraft-swap details, event days) to describe the flights.

Nothing here trains, scores, chooses or tunes a model, and no file is created. Besides data.py,
test_inputs.py and test_scoring.py, this is the only module allowed to unlock the test split
(read_gold_test): to read the Gold test rows, and only after the one-time marker of part 3 says
the test months were opened (they are spent; this analysis makes no choice on them).

The three models compared everywhere: the production model (the equal-weight average of XGBoost
and the cross-attention fusion), XGBoost and the fusion (cross-attention, seed 2026).
Intervals: whole days resampled 1,000 times (seed 2026), as in every earlier comparison; a group
spread over fewer than MIN_DAYS days gets no interval.

Groups (every test flight falls in exactly one group of each grouping):
- storm day = a thunderstorm at the origin that day (Gold aux_origin_storm_day), else clear day;
- time of day = scheduled local departure hour: morning before 12:00, midday 12:00-16:59,
  evening 17:00 or later;
- buffer = scheduled ground time after the previous leg (valid links only): short under 45 min,
  normal 45-89, long 90 or more, no valid previous leg (broken link or none);
- previous leg = its status at T_pred (Gold x_prev_status);
- delay known at T_pred = the largest delay known on the chain's earlier legs
  (x_chain_max_known_delay), nothing known when there is no earlier leg or nothing is known yet.
"""
from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.ingest.utils import load_config
from src.models import data, metrics, production, test_inputs, test_scoring
from src.models.fusion import DECISION_SEED, SEEDS, FusionSpec
from src.models.report_phase4 import config_run
from src.models.tracking import results_dir
from src.transform.schemas import PREV_STATUSES

MODELS = (("average", production.AVERAGE_RUN), ("xgboost", "xgboost"),
          ("fusion", production.FUSION_RUN))
NAMES = {"average": "average (production)", "xgboost": "XGBoost", "fusion": "fusion"}
THREE = "avg / XGB / fusion"
COLORS = {"average": "#257de0", "fusion": "#f47230", "xgboost": "#00b894"}
N_BOOT = 1000
MIN_DAYS = 10
# Gold test columns read for the flight details (the keys, labels and storm / event flags come
# with the saved predictions)
GOLD_DETAILS = ["id_flight_key", "id_airline", "id_flight_number", "id_dest", "id_tail",
                "x_dep_hour_local", "x_buffer_min", "x_prev_status", "x_prev_dep_delay",
                "x_prev_arr_delay", "x_prev_known_min_delay", "x_chain_leg_number",
                "x_chain_max_known_delay", "x_net_late_share", "x_o_metar_ts_weather",
                "x_o_metar_ts_remarks", "x_o_taf_ts", "x_d_taf_ts", "x_o_radar_share_ge40",
                "x_o_radar_max_dbz_near", "y_dep_delay", "aux_prev_break_reason_sched",
                "aux_buffer_min_sched", "aux_ArrDelay", "aux_CarrierDelay", "aux_WeatherDelay",
                "aux_NASDelay", "aux_SecurityDelay", "aux_LateAircraftDelay"]
CAUSES = {"aux_CarrierDelay": "airline", "aux_WeatherDelay": "weather",
          "aux_NASDelay": "air traffic system", "aux_SecurityDelay": "security",
          "aux_LateAircraftDelay": "late aircraft"}
# break reasons of the previous link that mostly mean an aircraft swap (docs/project_plan.md §23)
SWAP_REASONS = ("ground_too_short", "airport_mismatch")
VERY_LATE = 180               # minutes: "3 hours late or more"


# ---- reading ------------------------------------------------------------------------------------

def check_opened(cfg: dict) -> dict:
    """The one-time marker of part 3, after checking every frozen model has its test results:
    the Gold test rows are read only once the test months were opened and scored."""
    path = results_dir(cfg) / test_scoring.MARKER_FILE
    if not path.exists():
        raise data.TestSetLocked("the test months were not opened (no one-time marker): run "
                                 "Phase 4 part 3 first")
    missing = [e["run"] for e in production.read_freeze(cfg)["models"]
               if not test_scoring.is_finished(cfg, e["run"])]
    if missing:
        raise RuntimeError(f"{len(missing)} frozen models have no test results: {missing[:3]}")
    return json.loads(path.read_text(encoding="utf-8"))


def read_gold_test(cfg: dict, columns) -> pd.DataFrame:
    """The label_ok Gold rows of the test months, `columns` only (after check_opened)."""
    check_opened(cfg)
    months = test_inputs.test_months(cfg)
    return data.read_label_ok(cfg, months[0], months[-1], list(columns), allow_test=True)


def test_predictions(cfg: dict, model: str) -> pd.DataFrame:
    """The saved test predictions of one frozen model (production.model_frame layout)."""
    return production.model_frame(cfg, model, subdir=test_scoring.TEST_SUBDIR)


def analysis_frame(cfg: dict | None = None) -> pd.DataFrame:
    """One row per test flight: keys, labels, the three models' predictions (pred_ minutes,
    late_ chance, next_ next-leg minutes), the radar-gap flags and the Gold details."""
    cfg = cfg or load_config()
    check_opened(cfg)
    base = test_predictions(cfg, "xgboost")
    out = base[["id_flight_key", "id_date", "id_origin", "aux_origin_storm_day", "aux_event_day",
                "y_dep_delay", "y_dep_del15", "next_label_ok", "y_next_dep_delay",
                "y_next_dep_del15"]].copy()
    out["id_origin"] = out["id_origin"].astype(str)
    out["next_label_ok"] = out["next_label_ok"].astype(bool)
    for name, model in MODELS:
        frame = base if model == "xgboost" else production.aligned(base,
                                                                   test_predictions(cfg, model))
        out[f"pred_{name}"] = frame["pred_delay"].to_numpy(dtype="float64")
        out[f"late_{name}"] = frame["pred_late15"].to_numpy(dtype="float64")
        out[f"next_{name}"] = frame["pred_next_delay"].to_numpy(dtype="float64")
    flights = pd.read_parquet(results_dir(cfg) / test_inputs.FLIGHTS_FILE,
                              columns=["id_flight_key", "month", "radar_gap", "o_radar_gap",
                                       "d_radar_gap"])
    out = out.merge(flights, on="id_flight_key", how="left", validate="one_to_one")
    gold = read_gold_test(cfg, GOLD_DETAILS)
    out = out.merge(gold, on="id_flight_key", how="left", validate="one_to_one",
                    suffixes=("", "_gold"))
    if len(out) != len(base) or out["month"].isna().any() or out["y_dep_delay_gold"].isna().any():
        raise ValueError("the saved test predictions, the test flights and Gold do not hold the "
                         "same flights")
    if not np.array_equal(out["y_dep_delay_gold"].to_numpy("float64"),
                          out["y_dep_delay"].to_numpy("float64")):
        raise ValueError("Gold and the saved test predictions disagree on the label")
    return out.drop(columns="y_dep_delay_gold")


def production_thresholds(cfg: dict | None = None) -> dict:
    """{'best_f1', 'cheapest_cost', 'run', 'label'} of the production model, from the freeze."""
    freeze = production.read_freeze(cfg or load_config())
    entries = [e for e in freeze["models"] if e.get("production")]
    if len(entries) != 1:
        raise ValueError(f"the freeze lists {len(entries)} production models, not one")
    entry = entries[0]
    return {"best_f1": float(entry["thresholds"]["best_f1"]),
            "cheapest_cost": float(entry["thresholds"]["cheapest_cost"]),
            "run": entry["run"], "label": entry["label"]}


def alert_raised(f: pd.DataFrame, threshold: float) -> np.ndarray:
    """True where the production model raises an alert: its chance of a delay of 15 minutes or
    more reaches `threshold` (the frozen best-F1 threshold; an equal chance counts, as in
    metrics.at_threshold). An alert says "late", not how late."""
    return f["late_average"].to_numpy(dtype="float64") >= threshold


def swap_pattern(f: pd.DataFrame) -> np.ndarray:
    """True where the link to the previous leg has the aircraft-swap pattern (SWAP_REASONS).
    Analysis only: the inputs say "broken link", never why."""
    return f["aux_prev_break_reason_sched"].astype(str).isin(SWAP_REASONS).to_numpy()


# ---- groups: every flight in exactly one group --------------------------------------------------

STORM = ("storm day", "clear day")
TIMES = ("morning (before 12:00)", "midday (12:00-16:59)", "evening (17:00 or later)")
BUFFERS = ("short (under 45 min)", "normal (45-89 min)", "long (90 min or more)",
           "no valid previous leg")
GAP = ("radar gap (1-2 April)", "every other flight")
POSITIONS = ("1st leg of its chain", "2nd leg", "3rd leg", "4th or 5th leg", "6th leg or later")
KNOWN = ("nothing known", "on time or early", "under 15 min late", "15-59 min late",
         "60 min or more late")
# (upper edge, label): each bin is [previous edge, edge)
DELAYS = ((15, "on time (under 15 min)"), (60, "15-59 min"), (180, "1-3 h"), (360, "3-6 h"),
          (np.inf, "6 h or more"))
NEXT_DELAYS = ((15, "on time (under 15 min)"), (60, "15-59 min"), (180, "1-3 h"),
               (np.inf, "3 h or more"))
CHART_BINS = ((0, "early"), (15, "0-14 min"), (30, "15-29"), (60, "30-59"), (120, "1-2 h"),
              (180, "2-3 h"), (360, "3-6 h"), (720, "6-12 h"), (np.inf, "12 h +"))


def _categorical(values, order, what: str) -> pd.Categorical:
    """The group of every flight, in the fixed group order; stops if a flight falls in none."""
    values = pd.Series(np.asarray(values, dtype=object))
    missing = int((~values.isin(list(order))).sum())
    if missing:
        raise ValueError(f"{what}: {missing:,} flights fall in no group")
    return pd.Categorical(values, categories=list(order))


def _numbers(f: pd.DataFrame, column: str, *, allow_nan: bool) -> np.ndarray:
    values = f[column].to_numpy(dtype="float64")
    if not allow_nan and np.isnan(values).any():
        raise ValueError(f"{column}: missing values, the flight would fall in no group")
    return values


def delay_bins(values, bins=DELAYS, what: str = "delay") -> pd.Categorical:
    """Minutes -> the bin [previous edge, edge) of `bins` (a missing value fails)."""
    v = np.asarray(values, dtype="float64")
    if not np.isfinite(v).all():
        raise ValueError(f"{what}: missing or infinite minutes")
    labels = np.array([label for _, label in bins], dtype=object)
    position = np.searchsorted(np.array([edge for edge, _ in bins]), v, side="right")
    return _categorical(labels[position], labels, what)


def storm_group(f: pd.DataFrame) -> pd.Categorical:
    return _categorical(np.where(f["aux_origin_storm_day"].astype(bool), *STORM), STORM,
                        "storm day")


def hub_group(f: pd.DataFrame) -> pd.Categorical:
    hubs = f["id_origin"].astype(str)
    return _categorical(hubs, sorted(hubs.unique()), "hub")


def time_group(f: pd.DataFrame) -> pd.Categorical:
    hour = _numbers(f, "x_dep_hour_local", allow_nan=False)
    if ((hour < 0) | (hour > 23)).any():
        raise ValueError("x_dep_hour_local outside 0-23")
    return _categorical(np.select([hour < 12, hour < 17], TIMES[:2], TIMES[2]), TIMES,
                        "time of day")


def buffer_group(f: pd.DataFrame) -> pd.Categorical:
    b = _numbers(f, "x_buffer_min", allow_nan=True)
    return _categorical(np.select([np.isnan(b), b < 45, b < 90],
                                  [BUFFERS[3], BUFFERS[0], BUFFERS[1]], BUFFERS[2]),
                        BUFFERS, "buffer")


def status_group(f: pd.DataFrame) -> pd.Categorical:
    return _categorical(f["x_prev_status"].astype(object), PREV_STATUSES, "previous leg")


def month_group(f: pd.DataFrame) -> pd.Categorical:
    months = f["month"].astype(str)
    return _categorical(months, sorted(months.unique()), "month")


def gap_group(f: pd.DataFrame) -> pd.Categorical:
    return _categorical(np.where(f["radar_gap"].astype(bool), *GAP), GAP, "radar gap")


def position_group(f: pd.DataFrame) -> pd.Categorical:
    x = _numbers(f, "x_chain_leg_number", allow_nan=False)
    return _categorical(np.select([x <= 1, x == 2, x == 3, x <= 5], POSITIONS[:4],
                                  POSITIONS[4]), POSITIONS, "chain position")


def known_group(f: pd.DataFrame) -> pd.Categorical:
    k = _numbers(f, "x_chain_max_known_delay", allow_nan=True)
    return _categorical(np.select([np.isnan(k), k <= 0, k < 15, k < 60], KNOWN[:4], KNOWN[4]),
                        KNOWN, "known delay")


GROUPINGS = {"storm or clear day": storm_group, "hub": hub_group,
             "time of day (local)": time_group, "buffer before departure": buffer_group,
             "previous leg at T_pred": status_group, "month": month_group,
             "radar gap": gap_group}
NEXT_GROUPINGS = {"position in the chain": position_group,
                  "delay known at T_pred": known_group}


# ---- differences with day-block intervals -------------------------------------------------------

def difference(diff, days, n_boot: int = N_BOOT) -> dict:
    """Mean of a per-flight difference (e.g. |error a| - |error b|) and its 95 % day-block
    interval; no interval when the flights cover fewer than MIN_DAYS days."""
    diff = np.asarray(diff, dtype="float64")
    codes, n_days = metrics.day_codes(days)
    out = {"diff": float(diff.mean()), "low": np.nan, "high": np.nan, "days": n_days}
    if n_days >= MIN_DAYS:
        boot = metrics.day_block_bootstrap(days, metrics.DayBlockMean(diff, codes, n_days),
                                           n_boot)
        out["low"], out["high"] = metrics.interval(boot)
    return out


def difference_text(d: dict, digits: int = 2) -> str:
    if np.isnan(d["low"]):
        return f"{d['diff']:+.{digits}f} ({d['days']} days: no interval)"
    return f"{d['diff']:+.{digits}f} [{d['low']:+.{digits}f}, {d['high']:+.{digits}f}]"


def _mean(values) -> float:
    """Mean of an array; NaN (no warning) when it is empty."""
    values = np.asarray(values, dtype="float64")
    return float(values.mean()) if len(values) else float("nan")


def _three(values: dict, digits: int) -> str:
    return " / ".join("–" if not np.isfinite(values[m]) else f"{values[m]:.{digits}f}"
                      for m, _ in MODELS)


def _errors(f: pd.DataFrame, prefix: str = "pred", label: str = "y_dep_delay") -> dict:
    y = f[label].to_numpy(dtype="float64")
    return {m: np.abs(y - f[f"{prefix}_{m}"].to_numpy(dtype="float64")) for m, _ in MODELS}


# ---- how do the three models compare? -----------------------------------------------------------

def overall_table(f: pd.DataFrame) -> pd.DataFrame:
    """The three models on every test flight: MAE, MAE of the late flights, storm-day MAE,
    ROC-AUC, next-leg MAE."""
    err, nxt = _errors(f), _errors(f[f["next_label_ok"]], "next", "y_next_dep_delay")
    y15 = f["y_dep_del15"].to_numpy(dtype="float64")
    late, storm = y15 == 1, f["aux_origin_storm_day"].astype(bool).to_numpy()
    rows = {NAMES[m]: {"MAE (min)": err[m].mean(), "late-flight MAE": _mean(err[m][late]),
                       "storm-day MAE": _mean(err[m][storm]),
                       "ROC-AUC": metrics.roc_auc(y15, f[f"late_{m}"]),
                       "next-leg MAE": nxt[m].mean()} for m, _ in MODELS}
    out = pd.DataFrame.from_dict(rows, orient="index").round(
        {"MAE (min)": 3, "late-flight MAE": 2, "storm-day MAE": 2, "ROC-AUC": 4,
         "next-leg MAE": 3})
    out.index.name = f"test months ({len(f):,} flights)"
    return out


PAIRS = (("average - XGBoost", "average", "xgboost"), ("average - fusion", "average", "fusion"),
         ("fusion - XGBoost", "fusion", "xgboost"))


def overall_differences(f: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """MAE and next-leg MAE differences between the three models [95 % day-block interval]."""
    err = _errors(f)
    n = f[f["next_label_ok"]]
    nxt = _errors(n, "next", "y_next_dep_delay")
    rows = {label: {"MAE (min)": difference_text(difference(err[a] - err[b], f["id_date"],
                                                            n_boot), 3),
                    "next-leg MAE (min)": difference_text(difference(nxt[a] - nxt[b],
                                                                     n["id_date"], n_boot), 3)}
            for label, a, b in PAIRS}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "difference (95 % day-block interval)"
    return out


def group_table(f: pd.DataFrame, grouping: str, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Per group: flights, late share, MAE of the three models, the average - XGBoost MAE
    difference [95 % interval], the MAE of the late flights and the ROC-AUC of the three."""
    labels = GROUPINGS[grouping](f)
    y15 = f["y_dep_del15"].to_numpy(dtype="float64")
    err = _errors(f)
    days = f["id_date"].to_numpy()
    rows = {}
    for group in labels.categories:
        keep = np.asarray(labels == group)
        if not keep.any():
            continue
        late = keep & (y15 == 1)
        rows[group] = {
            "flights": f"{keep.sum():,}", "late (%)": f"{100 * y15[keep].mean():.1f}",
            f"MAE ({THREE})": _three({m: err[m][keep].mean() for m in err}, 2),
            "average - XGBoost": difference_text(difference(
                err["average"][keep] - err["xgboost"][keep], days[keep], n_boot)),
            f"late-flight MAE ({THREE})": _three({m: _mean(err[m][late]) for m in err}, 1),
            f"ROC-AUC ({THREE})": _three({m: metrics.roc_auc(
                y15[keep], f[f"late_{m}"].to_numpy()[keep]) for m in err}, 3)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = grouping
    return out


# ---- where does radar help? ---------------------------------------------------------------------

RADAR = (("with radar", FusionSpec()),
         ("without radar slots", FusionSpec(("tabular", "rotation", "text"))),
         ("radar source removed", FusionSpec(drop_sources=("radar",))))
AFTERNOON = (12, 20)          # local departure hours of the storm-day afternoons: 12:00-19:59
STRONG_ECHO = 1.0             # % of the origin crop at >= 40 dBZ at T_pred


def radar_predictions(cfg: dict, f: pd.DataFrame) -> dict:
    """{(configuration, seed): test minutes in the row order of f} for the full fusion, the
    fusion without the radar slots and the fusion without the radar source, seeds 2026-2028."""
    base = f[["id_flight_key"]]
    out = {}
    for label, spec in RADAR:
        for seed in SEEDS:
            frame = production.aligned(base, test_predictions(cfg, config_run(spec, seed)))
            out[(label, seed)] = frame["pred_delay"].to_numpy(dtype="float64")
    return out


def radar_subsets(f: pd.DataFrame) -> dict:
    """Flights where radar could matter: storm days, their afternoons (thunderstorms peak),
    strong echoes near the origin at T_pred (radar numbers known then), the radar-gap flights."""
    storm = f["aux_origin_storm_day"].astype(bool).to_numpy()
    hour = f["x_dep_hour_local"].to_numpy(dtype="float64")
    echo = f["x_o_radar_share_ge40"].to_numpy(dtype="float64")
    return {"every test flight": np.ones(len(f), dtype=bool), "storm days": storm,
            "storm-day afternoons (12:00-19:59)": storm & (hour >= AFTERNOON[0])
            & (hour < AFTERNOON[1]),
            "strong echoes near the origin at T_pred": np.nan_to_num(echo) >= STRONG_ECHO,
            "radar-gap flights (1-2 April)": f["radar_gap"].astype(bool).to_numpy()}


def radar_table(f: pd.DataFrame, preds: dict, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Per subset: the full fusion's MAE (seed 2026), each radar removal minus the full fusion
    (seed 2026, 95 % interval) and the same two differences averaged over the three seeds."""
    y = f["y_dep_delay"].to_numpy(dtype="float64")
    days = f["id_date"].to_numpy()
    rows = {}
    for name, keep in radar_subsets(f).items():
        err = {k: np.abs(y[keep] - v[keep]) for k, v in preds.items()}
        full = err[("with radar", DECISION_SEED)]
        row = {"flights": f"{keep.sum():,}", "MAE with radar": f"{full.mean():.2f}"}
        means = []
        for label, short in (("without radar slots", "no radar slots"),
                             ("radar source removed", "no radar source")):
            row[f"{short} - with"] = difference_text(difference(
                err[(label, DECISION_SEED)] - full, days[keep], n_boot))
            means.append(np.mean([err[(label, s)].mean() - err[("with radar", s)].mean()
                                  for s in SEEDS]))
        row["3-seed mean (slots / source)"] = f"{means[0]:+.2f} / {means[1]:+.2f}"
        rows[name] = row
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = f"test months, seed {DECISION_SEED}"
    return out


def radar_push_table(cfg: dict, f: pd.DataFrame, preds: dict) -> pd.DataFrame:
    """Storm days, validation (winter) and test months (summer), every seed: the mean predicted
    delay of the three radar configurations, how much the radar source raises it, and what that
    does to the storm-day MAE (with radar - radar source removed)."""
    storm = f["aux_origin_storm_day"].astype(bool).to_numpy()
    y = f["y_dep_delay"].to_numpy(dtype="float64")
    rows = {}
    for window in ("validation", "test months"):
        for seed in SEEDS:
            mean, mae = {}, {}
            for label, spec in RADAR:
                if window == "test months":
                    pred, truth = preds[(label, seed)][storm], y[storm]
                else:
                    frame = production.model_frame(cfg, config_run(spec, seed))
                    part = frame[frame["aux_origin_storm_day"].astype(bool)]
                    pred = part["pred_delay"].to_numpy(dtype="float64")
                    truth = part["y_dep_delay"].to_numpy(dtype="float64")
                mean[label], mae[label] = pred.mean(), np.abs(truth - pred).mean()
            rows[f"{window}, seed {seed}"] = {
                **{f"mean prediction: {label}": round(mean[label], 2) for label, _ in RADAR},
                "radar source adds (min)": round(mean["with radar"]
                                                 - mean["radar source removed"], 2),
                "storm-day MAE change": round(mae["with radar"] - mae["radar source removed"],
                                              2)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "storm days"
    return out


def storm_delay_facts(cfg: dict, f: pd.DataFrame) -> pd.DataFrame:
    """Real delays on the storm days of validation and of the test months (mean, median)."""
    val = production.model_frame(cfg, config_run(FusionSpec(), DECISION_SEED))
    rows = {}
    for window, frame in (("validation", val), ("test months", f)):
        y = frame.loc[frame["aux_origin_storm_day"].astype(bool), "y_dep_delay"]
        rows[window] = {"storm-day flights": f"{len(y):,}",
                        "real mean delay": round(float(y.mean()), 1),
                        "real median delay": round(float(y.median()), 1)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "storm days"
    return out


# ---- the next leg (propagation) -----------------------------------------------------------------

def next_group_table(f: pd.DataFrame, grouping: str, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Next-leg error per group of the next_label_ok flights: flights, late share of the next
    legs, next-leg MAE of the three models, average - XGBoost [95 % interval]."""
    n = f[f["next_label_ok"]]
    labels = NEXT_GROUPINGS[grouping](n)
    err = _errors(n, "next", "y_next_dep_delay")
    y15 = n["y_next_dep_del15"].to_numpy(dtype="float64")
    days = n["id_date"].to_numpy()
    rows = {}
    for group in labels.categories:
        keep = np.asarray(labels == group)
        if keep.any():
            rows[group] = {"flights": f"{keep.sum():,}",
                           "next legs late (%)": f"{100 * y15[keep].mean():.1f}",
                           f"next-leg MAE ({THREE})": _three({m: err[m][keep].mean()
                                                              for m in err}, 2),
                           "average - XGBoost": difference_text(difference(
                               err["average"][keep] - err["xgboost"][keep], days[keep],
                               n_boot))}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = grouping
    return out


def next_delay_table(f: pd.DataFrame, n_boot: int = N_BOOT) -> pd.DataFrame:
    """Next legs by their real delay: mean real delay, mean prediction and MAE of the three
    models, average - XGBoost [95 % interval]; plus every late next leg together."""
    n = f[f["next_label_ok"]]
    y = n["y_next_dep_delay"].to_numpy(dtype="float64")
    err = _errors(n, "next", "y_next_dep_delay")
    labels = delay_bins(y, NEXT_DELAYS, "next-leg delay")
    days = n["id_date"].to_numpy()
    groups = [(g, np.asarray(labels == g)) for g in labels.categories]
    groups.append(("every late next leg (15 min or more)", y >= 15))
    rows = {}
    for group, keep in groups:
        if not keep.any():
            continue
        rows[group] = {"flights": f"{keep.sum():,}", "mean real delay": f"{y[keep].mean():.1f}",
                       f"mean prediction ({THREE})": _three(
                           {m: n[f"next_{m}"].to_numpy()[keep].mean() for m in err}, 1),
                       f"next-leg MAE ({THREE})": _three({m: err[m][keep].mean() for m in err},
                                                         2),
                       "average - XGBoost": difference_text(difference(
                           err["average"][keep] - err["xgboost"][keep], days[keep], n_boot))}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "next legs by real delay"
    return out


# ---- the worst flights --------------------------------------------------------------------------

# the BTS causes say what delayed the flight, not when the problem started
REASONS = ("event day", "delay already known at T_pred", "aircraft swap pattern",
           "weather or air traffic (BTS cause)", "airline problem (BTS cause)",
           "late aircraft (BTS cause)", "other or no cause recorded")
KNOWN_BIG = 60                # minutes known at T_pred that a model should not miss


def worst_flights(f: pd.DataFrame, n: int = 20, model: str = "average") -> pd.DataFrame:
    """The n flights with the largest absolute error of `model`, worst first; equal errors are
    ordered by flight key, so the selection never depends on the row order."""
    err = np.abs(f["y_dep_delay"].to_numpy(dtype="float64")
                 - f[f"pred_{model}"].to_numpy(dtype="float64"))
    n = min(n, len(f))
    cut = np.partition(err, len(err) - n)[len(err) - n]
    candidates = np.flatnonzero(err >= cut)
    order = pd.DataFrame({"pos": candidates, "err": err[candidates],
                          "key": f["id_flight_key"].to_numpy(dtype=object)[candidates]}
                         ).sort_values(["err", "key"], ascending=[False, True], kind="mergesort")
    out = f.iloc[order["pos"].to_numpy()[:n]].copy()
    out["abs_error"] = order["err"].to_numpy()[:n]
    return out.reset_index(drop=True)


def bts_causes(row) -> list[tuple[str, float]]:
    """The BTS cause columns of one flight with minutes > 0, largest first (analysis only:
    known after the flight)."""
    found = [(name, float(row[col])) for col, name in CAUSES.items()
             if pd.notna(row[col]) and row[col] > 0]
    return sorted(found, key=lambda kv: -kv[1])


def known_text(row) -> str:
    """What the inputs said about the aircraft at T_pred (+ the swap pattern, analysis only)."""
    status = str(row["x_prev_status"])
    if status == "in the air":
        return f"previous leg in the air, {row['x_prev_dep_delay']:+.0f} min"
    if status == "arrived":
        return f"previous leg arrived, {row['x_prev_arr_delay']:+.0f} min"
    if status == "late, still on the ground":
        return f"previous leg still on the ground, {row['x_prev_known_min_delay']:.0f}+ min late"
    if status == "broken link":
        reason, ground = str(row["aux_prev_break_reason_sched"]), row["aux_buffer_min_sched"]
        if reason == "ground_too_long":
            return f"long stop before ({ground / 60:.1f} h), nothing known"
        if reason == "airport_mismatch":
            return "swap pattern: previous leg ended at another airport"
        if reason == "ground_too_short":
            return ("swap pattern: legs overlap" if pd.notna(ground) and ground < 0
                    else "swap pattern: turnaround under 20 min")
    return status.replace("not due yet", "previous leg not due yet")


def reason(row) -> str:
    """One reason per flight from the data, first that applies: event day; a delay of KNOWN_BIG
    minutes or more already known at T_pred; the aircraft-swap pattern of the previous link;
    else the largest BTS cause (weather / air traffic system, airline, late aircraft)."""
    if pd.notna(row["aux_event_day"]):
        return REASONS[0]
    known = row["x_chain_max_known_delay"]
    if pd.notna(known) and known >= KNOWN_BIG:
        return REASONS[1]
    if str(row["aux_prev_break_reason_sched"]) in SWAP_REASONS:
        return REASONS[2]
    causes = bts_causes(row)
    top = causes[0][0] if causes else None
    return {"weather": REASONS[3], "air traffic system": REASONS[3], "airline": REASONS[4],
            "late aircraft": REASONS[5]}.get(top, REASONS[6])


def worst_table(worst: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """One line per worst flight: the flight, real and predicted delay (production model), its
    chance of a 15+ min delay and whether it raised an alert (alert_raised), what was known at
    T_pred, the BTS causes (analysis only) and the reason."""
    alerts = alert_raised(worst, threshold)
    rows = []
    for (i, r), alert in zip(worst.iterrows(), alerts, strict=True):
        causes = ", ".join(f"{name} {minutes:,.0f}" for name, minutes in bts_causes(r)[:2])
        rows.append({"#": i + 1,
                     "flight (local hour)": f"{r['id_date']:%d %b} {r['id_airline']} "
                                            f"{r['id_flight_number']:.0f} {r['id_origin']}-"
                                            f"{r['id_dest']} {r['x_dep_hour_local']:02.0f}h",
                     "real / predicted (min)": f"{r['y_dep_delay']:,.0f} / "
                                               f"{r['pred_average']:.0f}",
                     "chance of 15+ min / alert": f"{r['late_average']:.2f} / "
                                                  f"{'yes' if alert else 'no'}",
                     "known at T_pred": known_text(r),
                     "BTS causes, min (analysis only)": causes or "none recorded",
                     "reason": reason(r)})
    return pd.DataFrame(rows).set_index("#")


def reason_counts(worst: pd.DataFrame) -> pd.DataFrame:
    """The worst flights grouped by reason: flights and their median real delay."""
    reasons = worst.apply(reason, axis=1)
    hours = worst["y_dep_delay"].to_numpy(dtype="float64") / 60
    out = (pd.DataFrame({"reason": reasons.to_numpy(), "hours": hours})
           .groupby("reason").agg(flights=("hours", "size"), **{"median real delay (h)":
                                                                ("hours", "median")})
           .sort_values(["flights", "median real delay (h)"], ascending=False).round(1))
    return out


def airline_table(f: pd.DataFrame, worst: pd.DataFrame, top: int = 5) -> pd.DataFrame:
    """Share of each airline among all test flights, the flights 6 h or more late, the worst."""
    airline = f["id_airline"].astype(str)
    huge = f["y_dep_delay"].to_numpy(dtype="float64") >= 360
    names = airline[huge].value_counts().index[:top]
    worst_airline = worst["id_airline"].astype(str)
    rows = {a: {"all test flights (%)": round(100 * (airline == a).mean(), 1),
                "6 h or more late (%)": round(100 * (airline[huge] == a).mean(), 1),
                f"{len(worst)} worst flights": int((worst_airline == a).sum())}
            for a in names}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "airline"
    return out


# ---- what can be foreseen 2 hours before departure? ---------------------------------------------

def delay_size_table(f: pd.DataFrame, threshold: float) -> pd.DataFrame:
    """Flights by real delay: count (share), share of the production model's total error, mean
    real delay, mean prediction of the three models, share for which the production model raised
    an alert (alert_raised), share with 60+ min already known at T_pred, share with the
    aircraft-swap pattern."""
    y = f["y_dep_delay"].to_numpy(dtype="float64")
    labels = delay_bins(y)
    err = _errors(f)
    alert = alert_raised(f, threshold)
    known = np.nan_to_num(f["x_chain_max_known_delay"].to_numpy(dtype="float64"),
                          nan=-np.inf) >= KNOWN_BIG
    swap = swap_pattern(f)
    total = err["average"].sum()
    rows = {}
    for group in labels.categories:
        keep = np.asarray(labels == group)
        if not keep.any():
            continue
        rows[group] = {"flights (share)": f"{keep.sum():,} ({100 * keep.mean():.1f} %)",
                       "share of the error (%)": round(100 * err["average"][keep].sum() / total,
                                                       1),
                       "mean real delay": round(y[keep].mean(), 1),
                       f"mean prediction ({THREE})": _three(
                           {m: f[f"pred_{m}"].to_numpy()[keep].mean() for m in err}, 1),
                       "alert raised (%)": round(100 * alert[keep].mean(), 1),
                       f"{KNOWN_BIG}+ min known at T_pred (%)": round(100 * known[keep].mean(),
                                                                      1),
                       "swap pattern (%)": round(100 * swap[keep].mean(), 1)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "real delay"
    return out


def known_delay_outcomes(f: pd.DataFrame) -> pd.DataFrame:
    """Flights by the delay already known at T_pred on their chain: real delay (mean, median)
    and the production model's mean prediction; does a known delay carry over?"""
    k = f["x_chain_max_known_delay"].to_numpy(dtype="float64")
    groups = (("nothing known", np.isnan(k)), ("under 60 min", k < 60),
              ("60-179 min", (k >= 60) & (k < 180)), ("180 min or more", k >= 180))
    y = f["y_dep_delay"]
    rows = {}
    for name, keep in groups:
        if not keep.any():
            continue
        rows[name] = {"flights": f"{keep.sum():,}",
                      "mean known delay": round(float(np.nanmean(k[keep])), 1)
                      if not np.isnan(k[keep]).all() else "–",
                      "real delay: mean / median": f"{y[keep].mean():.1f} / {y[keep].median():.0f}",
                      "mean prediction (average)": round(float(f.loc[keep, "pred_average"]
                                                               .mean()), 1),
                      "late (%)": round(100 * float(f.loc[keep, "y_dep_del15"].mean()), 1)}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "delay known at T_pred"
    return out


def delay_size_chart(f: pd.DataFrame, model: str = "average"):
    """Mean prediction of one model (the production average by default; XGBoost and the fusion
    lie on almost the same line, see delay_size_table) against the real delay, in bins of real
    delay, with the mean real delay of each bin as the reference line."""
    y = f["y_dep_delay"].to_numpy(dtype="float64")
    p = f[f"pred_{model}"].to_numpy(dtype="float64")
    labels = delay_bins(y, CHART_BINS)
    names = [g for g in labels.categories if (labels == g).any()]
    x = np.arange(len(names))
    real = [y[np.asarray(labels == g)].mean() for g in names]
    predicted = [p[np.asarray(labels == g)].mean() for g in names]
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.plot(x, real, color="#666666", linewidth=1.4, linestyle="--", marker="o", markersize=4,
            label="real delay (mean)", zorder=2)
    ax.plot(x, predicted, color=COLORS[model], linewidth=2, marker="o", markersize=5,
            label=f"{NAMES[model]}: mean prediction", zorder=3)
    for value, text in ((real[-1], f"real: {real[-1]:,.0f} min"),
                        (predicted[-1], f"predicted: {predicted[-1]:,.0f} min")):
        ax.annotate(text, (x[-1], value), xytext=(8, 0), textcoords="offset points",
                    fontsize=8, color="#191919", va="center")
    ax.set_xticks(x, names, fontsize=8)
    ax.set_xlim(-0.3, len(names) + 0.9)
    ax.set_xlabel("real departure delay of the flight")
    ax.set_ylabel("minutes")
    ax.grid(axis="y", color="#eeeeee", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left")
    ax.set_title("Test months: predictions stop near one hour, real delays do not", fontsize=10)
    fig.tight_layout()
    plt.close(fig)
    return fig


# ---- does the tail number give the model hindsight? ---------------------------------------------

def swap_table(f: pd.DataFrame, threshold: float, n_boot: int = N_BOOT) -> pd.DataFrame:
    """The scores with and without the flights whose previous link has the aircraft-swap pattern.

    BTS Tail_Number is the aircraft that really flew. A swap decided after T_pred can therefore
    reach the inputs as a broken link: hindsight that a real system would not have. Per group:
    flights, late share, mean chance given by the production model, MAE and ROC-AUC of the
    production model and XGBoost, their MAE difference [95 % interval], and the share of the
    flights 3 h late or more for which the production model raised an alert (alert_raised)."""
    y = f["y_dep_delay"].to_numpy(dtype="float64")
    y15 = f["y_dep_del15"].to_numpy(dtype="float64")
    chance = {m: f[f"late_{m}"].to_numpy(dtype="float64") for m in ("average", "xgboost")}
    err, days, alert = _errors(f), f["id_date"].to_numpy(), alert_raised(f, threshold)
    swap = swap_pattern(f)
    broken = (f["x_prev_status"].astype(str) == "broken link").to_numpy()
    groups = (("every test flight", np.ones(len(f), dtype=bool)),
              ("without the swap pattern", ~swap), ("swap pattern only", swap),
              ("other broken links", broken & ~swap))
    rows = {}
    for group, keep in groups:
        if not keep.any():
            continue
        very_late = _mean(alert[keep & (y >= VERY_LATE)])
        rows[group] = {
            "flights": f"{keep.sum():,}", "late (%)": f"{100 * y15[keep].mean():.1f}",
            "mean chance given (%)": f"{100 * chance['average'][keep].mean():.1f}",
            "MAE (avg / XGB)": " / ".join(f"{err[m][keep].mean():.3f}" for m in chance),
            "average - XGBoost": difference_text(difference(
                err["average"][keep] - err["xgboost"][keep], days[keep], n_boot), 3),
            "ROC-AUC (avg / XGB)": " / ".join(
                f"{metrics.roc_auc(y15[keep], p[keep]):.4f}" for p in chance.values()),
            "alert raised, 3 h+ late (%)": "–" if np.isnan(very_late)
            else f"{100 * very_late:.1f}"}
    out = pd.DataFrame.from_dict(rows, orient="index")
    out.index.name = "test months"
    return out
