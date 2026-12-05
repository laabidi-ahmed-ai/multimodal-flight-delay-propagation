"""Every metric of Phase 2 (docs/project_plan.md section 12). Pure functions: arrays in,
numbers / small tables out. Each one has a unit test in tests/test_metrics.py.

- minutes: MAE on every flight, on the late flights, on storm days at the origin;
- late or not (>= 15 min): ROC-AUC, PR-AUC, precision / recall / F1 at a threshold chosen on
  VALIDATION (the one with the best F1), calibration (ECE, reliability table), and the
  cost-style metric (costs = stated assumptions from config.yaml, with a sensitivity table);
- the day-block bootstrap: resample whole days to see how much a difference between two models
  changes from one set of days to another.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score

SEED = 2026                 # every random draw of the metrics (bootstrap) starts from it
LATE_MIN = 15               # a flight is "late" from 15 min (BTS DepDel15)
N_BINS = 10                 # calibration bins of width 0.1


def _arrays(*values) -> list[np.ndarray]:
    return [np.asarray(v, dtype="float64") for v in values]


# ---- minutes ------------------------------------------------------------------------------------

def mae(y, pred, mask=None) -> float:
    """Mean absolute error in minutes (only the rows where mask is True, if given)."""
    y, pred = _arrays(y, pred)
    if mask is not None:
        mask = np.asarray(mask, dtype=bool)
        y, pred = y[mask], pred[mask]
    return float(np.mean(np.abs(y - pred))) if len(y) else float("nan")


def minutes_metrics(y, pred, late, storm) -> dict:
    """MAE on every flight, on the late ones (>= 15 min) and on origin storm days."""
    late, storm = np.asarray(late, dtype=bool), np.asarray(storm, dtype=bool)
    return {"mae": mae(y, pred), "mae_late": mae(y, pred, late),
            "mae_storm": mae(y, pred, storm)}


# ---- late or not --------------------------------------------------------------------------------

def roc_auc(y, score) -> float:
    """Chance that a random late flight gets a higher score than a random on-time one (0.5 =
    coin toss). NaN when only one class is present."""
    y, score = _arrays(y, score)
    return float(roc_auc_score(y, score)) if 0 < y.sum() < len(y) else float("nan")


def pr_auc(y, score) -> float:
    """Average precision: the area under the precision-recall curve (base rate = no skill)."""
    y, score = _arrays(y, score)
    return float(average_precision_score(y, score)) if y.sum() > 0 else float("nan")


def at_threshold(y, score, threshold: float) -> dict:
    """Alerts = score >= threshold. Precision = share of alerts that were late; recall = share
    of late flights that got an alert; F1 = their harmonic mean."""
    y, score = _arrays(y, score)
    alert, late = score >= threshold, y == 1
    tp, fp = int(np.sum(alert & late)), int(np.sum(alert & ~late))
    fn, tn = int(np.sum(~alert & late)), int(np.sum(~alert & ~late))
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
    return {"threshold": float(threshold), "precision": precision, "recall": recall, "f1": f1,
            "alert_share": float(np.mean(alert)), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def best_f1_threshold(y, score) -> float:
    """The threshold with the best F1 on these rows. Call it on VALIDATION only: the same
    threshold is then used unchanged on any other period (Phase 4: the test)."""
    y, score = _arrays(y, score)
    precision, recall, thresholds = precision_recall_curve(y, score)
    with np.errstate(divide="ignore", invalid="ignore"):
        f1 = np.where(precision + recall > 0, 2 * precision * recall / (precision + recall), 0)
    return float(thresholds[int(np.argmax(f1[:-1]))])   # the last point has no threshold


def ece(y, prob, n_bins: int = N_BINS) -> float:
    """Expected calibration error: in each probability bin, |share really late - mean
    probability|, weighted by the share of rows in the bin. 0 = perfectly calibrated."""
    table = reliability_table(y, prob, n_bins)
    return float((table["rows"] / table["rows"].sum()
                  * (table["observed"] - table["predicted"]).abs()).sum())


def reliability_table(y, prob, n_bins: int = N_BINS) -> pd.DataFrame:
    """One row per non-empty probability bin [k/n, (k+1)/n): rows, mean predicted probability,
    observed share of late flights (the data of the reliability plot)."""
    y, prob = _arrays(y, prob)
    bins = np.clip((prob * n_bins).astype(int), 0, n_bins - 1)     # probability 1.0 -> last bin
    frame = pd.DataFrame({"bin": bins, "y": y, "p": prob})
    table = frame.groupby("bin").agg(rows=("y", "size"), predicted=("p", "mean"),
                                     observed=("y", "mean")).reset_index()
    table["bin_from"] = table["bin"] / n_bins
    return table[["bin_from", "rows", "predicted", "observed"]]


def alert_cost(y, alert, cost_missed: float, cost_false_alarm: float, per: int = 1000) -> float:
    """Cost of an alert rule per `per` flights: missed late flights x cost_missed + false
    alarms x cost_false_alarm. The costs are STATED ASSUMPTIONS (config.yaml), not airline
    figures."""
    y, alert = np.asarray(y) == 1, np.asarray(alert, dtype=bool)
    missed, false_alarms = np.sum(y & ~alert), np.sum(~y & alert)
    return float(per * (missed * cost_missed + false_alarms * cost_false_alarm) / len(y))


def best_cost_threshold(y, score, cost_missed: float, cost_false_alarm: float) -> float:
    """The threshold with the LOWEST alert cost on these rows (alerts = score >= threshold;
    +inf = no alert at all). Like best_f1_threshold: call it on VALIDATION only."""
    y, score = _arrays(y, score)
    order = np.argsort(-score, kind="mergesort")
    s, late = score[order], y[order] == 1
    last_of_value = np.r_[s[1:] != s[:-1], True]       # alerting every row with score >= s[i]
    tp = np.cumsum(late)[last_of_value]
    fp = np.cumsum(~late)[last_of_value]
    cost = cost_missed * (late.sum() - tp) + cost_false_alarm * fp
    best = int(np.argmin(cost))
    if cost[best] >= cost_missed * late.sum():           # no alert is at least as cheap
        return float("inf")
    return float(s[last_of_value][best])


def cost_sensitivity(y, scores: dict, cost_missed: float, false_alarm_costs) -> pd.DataFrame:
    """Cost per 1,000 flights for several assumed false-alarm costs (the missed-delay cost stays
    `cost_missed`), one row per false-alarm cost. For each score ({name: score}) the threshold
    is the cheapest one FOR THAT COST (best_cost_threshold, on validation). Two fixed rules are
    added as references: no alert at all, and an alert for every flight."""
    y = np.asarray(y, dtype="float64")
    rows = []
    for fa in false_alarm_costs:
        row = {"false_alarm_cost": float(fa),
               "no alerts": alert_cost(y, np.zeros(len(y), bool), cost_missed, fa),
               "alert every flight": alert_cost(y, np.ones(len(y), bool), cost_missed, fa)}
        for name, score in scores.items():
            score = np.asarray(score, dtype="float64")
            threshold = best_cost_threshold(y, score, cost_missed, fa)
            row[name] = alert_cost(y, score >= threshold, cost_missed, fa)
        rows.append(row)
    return pd.DataFrame(rows)


# ---- day-block bootstrap ------------------------------------------------------------------------

class WeightedAUC:
    """ROC-AUC with row weights, fast when the same rows are scored with many weight vectors
    (the bootstrap): rows are sorted by score ONCE; each call is then a few sums. Ties count
    one half, as in sklearn. weight = how many times a row is drawn (0, 1, 2, ...)."""

    def __init__(self, y, score):
        y, score = _arrays(y, score)
        self.order = np.argsort(score, kind="mergesort")
        self.late = y[self.order] == 1
        s = score[self.order]
        self.starts = np.flatnonzero(np.r_[True, s[1:] != s[:-1]])   # first row of each tie

    def __call__(self, weight) -> float:
        w = np.asarray(weight, dtype="float64")[self.order]
        pos = np.add.reduceat(np.where(self.late, w, 0.0), self.starts)   # per score value
        neg = np.add.reduceat(np.where(self.late, 0.0, w), self.starts)
        neg_below = np.cumsum(neg) - neg                  # negatives with a LOWER score
        total = pos.sum() * neg.sum()
        return float((pos * (neg_below + 0.5 * neg)).sum() / total) if total else float("nan")


def day_codes(days) -> tuple[np.ndarray, int]:
    """(day number of each row, number of days): days numbered 0, 1, ... in date order."""
    codes, uniques = pd.factorize(pd.Series(days), sort=True)
    return codes, len(uniques)


def day_block_bootstrap(days, statistic, n_boot: int = 1000, seed: int = SEED) -> np.ndarray:
    """Resample whole DAYS with replacement n_boot times and return statistic(drawn) for each
    resample, where drawn[k] = how many times day k (day_codes order) was drawn. The flights of
    one day are always kept or dropped together: they share the weather and the airport state,
    so they are not independent. Row weights, if needed: drawn[codes]. Same seed -> same
    numbers."""
    _, n_days = day_codes(days)
    rng = np.random.default_rng(seed)
    out = [statistic(np.bincount(rng.integers(0, n_days, size=n_days), minlength=n_days))
           for _ in range(n_boot)]
    return np.asarray(out, dtype="float64")


class DayBlockMean:
    """Mean of a per-row value when whole days get weights: per-day sums and counts are kept,
    so each call costs one small dot product (exactly the weighted mean of the rows)."""

    def __init__(self, values, codes, n_days: int):
        values = np.asarray(values, dtype="float64")
        self.sums = np.bincount(codes, weights=values, minlength=n_days)
        self.counts = np.bincount(codes, minlength=n_days).astype("float64")

    def __call__(self, drawn) -> float:
        drawn = np.asarray(drawn, dtype="float64")
        return float(drawn @ self.sums / (drawn @ self.counts))


class DayBlockAUC:
    """ROC-AUC when whole days get weights.

    Computed once: pairs[a, b] = how many (late flight of day a, on-time flight of day b) pairs the
    score orders correctly (ties count one half). The AUC of day weights c is then
    c.pairs.c / ((c.late)(c.on_time)): exactly the weighted AUC of the rows (WeightedAUC), but a
    resample costs a small days x days product instead of a sort.
    """

    def __init__(self, y, score, codes, n_days: int):
        y, score = _arrays(y, score)
        late = y == 1
        late_score, late_day = score[late], codes[late]
        self.pairs = np.zeros((n_days, n_days))
        for day in range(n_days):
            on_time = np.sort(score[~late & (codes == day)])
            below = np.searchsorted(on_time, late_score, side="left")
            ties = np.searchsorted(on_time, late_score, side="right") - below
            self.pairs[:, day] = np.bincount(late_day, weights=below + 0.5 * ties,
                                             minlength=n_days)
        self.late = np.bincount(late_day, minlength=n_days).astype("float64")
        self.on_time = np.bincount(codes[~late], minlength=n_days).astype("float64")

    def __call__(self, drawn) -> float:
        c = np.asarray(drawn, dtype="float64")
        total = (c @ self.late) * (c @ self.on_time)
        return float(c @ self.pairs @ c / total) if total else float("nan")


def interval(values, level: float = 0.95) -> tuple[float, float]:
    """The central `level` interval of bootstrap values (percentiles 2.5 and 97.5 for 95 %)."""
    tail = 100 * (1 - level) / 2
    low, high = np.percentile(np.asarray(values, dtype="float64"), [tail, 100 - tail])
    return float(low), float(high)


def weighted_mae(abs_error, weight) -> float:
    """Mean of the absolute errors with row weights."""
    w = np.asarray(weight, dtype="float64")
    return float(np.sum(w * np.asarray(abs_error, dtype="float64")) / np.sum(w))
