"""Tests of the Phase 2 metrics and simple rules (src/models/metrics.py, src/models/rules.py)
and of permutation importance (src/models/boosting.py). Hand-made inputs only."""
import numpy as np
import pandas as pd
import pytest
import xgboost as xgb
from sklearn.metrics import roc_auc_score

from src.models import boosting, metrics, rules

NAN = float("nan")


# ---- minutes ------------------------------------------------------------------------------------

def test_mae():
    y, pred = [0, 10, -5, 30], [2, 10, 0, 0]
    assert metrics.mae(y, pred) == pytest.approx((2 + 0 + 5 + 30) / 4)
    assert metrics.mae(y, pred, mask=[False, False, False, True]) == 30
    out = metrics.minutes_metrics(y, pred, late=[0, 0, 0, 1], storm=[1, 1, 0, 0])
    assert out == {"mae": pytest.approx(9.25), "mae_late": 30, "mae_storm": 1.0}


# ---- late or not --------------------------------------------------------------------------------

def test_ece_on_a_toy_example():
    # bin 0.1-0.2: predicted 0.1 x 10 rows, 1 late -> observed 0.1 = perfectly calibrated
    assert metrics.ece([1] + [0] * 9, [0.1] * 10) == pytest.approx(0.0)
    # bin 0.9-1.0: predicted 0.9, nobody late -> gap 0.9
    assert metrics.ece([0] * 10, [0.9] * 10) == pytest.approx(0.9)
    # two bins of 5 rows: gaps |0.2 - 0.2| and |0.4 - 0.8| -> 0.5 * 0 + 0.5 * 0.4 = 0.2
    y = [1, 0, 0, 0, 0] + [1, 1, 0, 0, 0]
    p = [0.2] * 5 + [0.8] * 5
    assert metrics.ece(y, p) == pytest.approx(0.2)
    table = metrics.reliability_table(y, p)
    assert table["rows"].tolist() == [5, 5]
    assert table["observed"].tolist() == pytest.approx([0.2, 0.4])
    assert metrics.reliability_table([1], [1.0])["bin_from"].tolist() == [0.9]   # 1.0 -> last bin


def test_threshold_chosen_on_validation():
    # validation: late flights have scores 0.6, 0.7, 0.9; on-time 0.1, 0.2, 0.65
    y_val = [0, 0, 1, 0, 1, 1]
    s_val = [0.1, 0.2, 0.6, 0.65, 0.7, 0.9]
    threshold = metrics.best_f1_threshold(y_val, s_val)
    assert threshold == 0.6                      # alerts {0.6, 0.65, 0.7, 0.9}: F1 = 6/7
    best = metrics.at_threshold(y_val, s_val, threshold)
    assert best["f1"] == pytest.approx(6 / 7)
    assert best["precision"] == pytest.approx(0.75) and best["recall"] == 1.0
    for other in sorted(set(s_val)):             # no other threshold does better ON VALIDATION
        assert metrics.at_threshold(y_val, s_val, other)["f1"] <= best["f1"] + 1e-12
    # the chosen threshold is then used unchanged on another period (never re-chosen there)
    later = metrics.at_threshold([1, 0, 1], [0.59, 0.61, 0.95], threshold)
    assert (later["tp"], later["fp"], later["fn"]) == (1, 1, 1)


def test_cost_metric_and_cheapest_threshold():
    y = [1, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    assert metrics.alert_cost(y, [True] * 10, 1.0, 0.2) == pytest.approx(1000 * 8 * 0.2 / 10)
    assert metrics.alert_cost(y, [False] * 10, 1.0, 0.2) == pytest.approx(1000 * 2 / 10)
    # the highest score (0.9) is an on-time flight; the late ones score 0.5 and 0.4
    score = [0.5, 0.4, 0.9, 0.3, 0.2, 0.1, 0.05, 0.04, 0.02, 0.01]
    # alert >= 0.4 catches both late flights with one false alarm: cost 0.2 (the cheapest)
    assert metrics.best_cost_threshold(y, score, 1.0, 0.2) == 0.4
    # a false alarm costing 3: every alert rule costs >= 3, no alert at all costs 2
    assert metrics.best_cost_threshold(y, score, 1.0, 3.0) == float("inf")
    table = metrics.cost_sensitivity(y, {"model": score}, 1.0, [0.2, 3.0])
    assert table["model"].tolist() == pytest.approx([20.0, 200.0])
    assert table["no alerts"].tolist() == pytest.approx([200.0, 200.0])


def test_auc_helpers():
    assert metrics.roc_auc([0, 0, 1, 1], [0.1, 0.4, 0.35, 0.8]) == pytest.approx(0.75)
    assert np.isnan(metrics.roc_auc([1, 1], [0.2, 0.3]))          # one class only
    assert metrics.pr_auc([0, 1], [0.1, 0.9]) == pytest.approx(1.0)


def test_weighted_auc_matches_sklearn_with_ties():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    score = np.round(rng.normal(size=500) + y, 1)                 # many ties
    weight = rng.integers(0, 3, 500).astype(float)
    fast = metrics.WeightedAUC(y, score)
    assert fast(weight) == pytest.approx(roc_auc_score(y, score, sample_weight=weight))
    assert fast(np.ones(500)) == pytest.approx(roc_auc_score(y, score))


# ---- day-block bootstrap ------------------------------------------------------------------------

def test_day_block_bootstrap_resamples_whole_days():
    days = np.repeat(pd.date_range("2026-01-01", periods=5).to_numpy(), [3, 1, 4, 2, 5])
    codes, n_days = metrics.day_codes(days)
    assert n_days == 5 and codes.tolist() == [0] * 3 + [1] + [2] * 4 + [3] * 2 + [4] * 5
    errors = np.arange(15, dtype=float)
    mean_of_days = metrics.DayBlockMean(errors, codes, n_days)
    seen = []

    def statistic(drawn):
        seen.append(drawn)
        return mean_of_days(drawn)

    values = metrics.day_block_bootstrap(days, statistic, n_boot=50, seed=7)
    for drawn, value in zip(seen, values, strict=True):
        assert len(drawn) == 5 and drawn.sum() == 5          # 5 days drawn, with replacement
        # every flight of a drawn day counts as many times as its day was drawn
        assert value == pytest.approx(metrics.weighted_mae(errors, drawn[codes]))
    assert any(d.max() > 1 for d in seen)                   # some day drawn twice
    assert any((d == 0).any() for d in seen)                # some day not drawn


def test_day_block_bootstrap_is_reproducible_with_a_seed():
    days = np.repeat(np.arange(30), 10)
    codes, n_days = metrics.day_codes(days)
    errors = np.abs(np.random.default_rng(1).normal(size=300))
    mean_error = metrics.DayBlockMean(errors, codes, n_days)
    first = metrics.day_block_bootstrap(days, mean_error, n_boot=200, seed=2026)
    again = metrics.day_block_bootstrap(days, mean_error, n_boot=200, seed=2026)
    other = metrics.day_block_bootstrap(days, mean_error, n_boot=200, seed=1)
    assert np.array_equal(first, again) and not np.array_equal(first, other)
    low, high = metrics.interval(first)
    assert low < errors.mean() < high


def test_day_block_auc_equals_the_weighted_auc_of_the_rows():
    rng = np.random.default_rng(5)
    days = np.repeat(np.arange(12), 40)
    y = (rng.random(480) < 0.3).astype(float)
    score = np.round(rng.normal(size=480) + y, 1)           # ties included
    codes, n_days = metrics.day_codes(days)
    by_day = metrics.DayBlockAUC(y, score, codes, n_days)
    drawn = np.bincount(rng.integers(0, n_days, n_days), minlength=n_days)
    expected = roc_auc_score(y, score, sample_weight=drawn[codes])
    assert by_day(drawn) == pytest.approx(expected)
    assert by_day(drawn) == pytest.approx(metrics.WeightedAUC(y, score)(drawn[codes]))
    assert by_day(np.ones(n_days)) == pytest.approx(roc_auc_score(y, score))


# ---- simple rules -------------------------------------------------------------------------------

def test_naive_upstream_each_status():
    rows = pd.DataFrame({
        "x_prev_status": pd.Categorical(
            ["arrived", "in the air", "late, still on the ground", "not due yet",
             "broken link", "no previous leg", "no delay data", "arrived", None]),
        "x_prev_arr_delay": [25, NAN, NAN, NAN, NAN, NAN, NAN, -5, NAN],
        "x_prev_dep_delay": [20, 12, NAN, NAN, NAN, NAN, NAN, -3, NAN],
        "x_prev_known_min_delay": [NAN, NAN, 30, NAN, NAN, NAN, NAN, NAN, NAN],
        "x_buffer_min": [40, 90, 20, NAN, NAN, NAN, 60, 60, NAN],
    })
    # arrived -> arrival delay (not the departure delay), in the air -> departure delay,
    # late on the ground -> the delay known so far, every other status -> 0
    assert rules.upstream_delay(rows).tolist() == [25, 12, 30, 0, 0, 0, 0, -5, 0]
    # max(0, upstream - (buffer - 30)); missing buffer -> no slack
    # 25 - 10 = 15 | 12 - 60 < 0 -> 0 | 30 + 10 = 40 | 0 | 0 | 0 | 0 - 30 -> 0 | -5 - 30 -> 0 | 0
    assert rules.upstream_with_buffer(rows).tolist() == [15, 0, 40, 0, 0, 0, 0, 0, 0]


def test_constant_rules():
    assert rules.constant_delay(pd.Series([-5, -1, 0, 30, NAN])) == -0.5
    assert rules.constant_rate(pd.Series([0, 1, 0, 0])) == 0.25


# ---- permutation importance ---------------------------------------------------------------------

def test_permutation_importance_finds_the_useful_input_and_keeps_types():
    rng = np.random.default_rng(3)
    n = 3000
    x = pd.DataFrame({"x_useful": rng.normal(size=n).astype("float32"),
                      "x_noise": rng.normal(size=n).astype("float32"),
                      "x_cat": pd.Categorical(rng.choice(["a", "b"], n))})
    y = (x["x_useful"] > 0).astype("float32")
    model = xgb.train({"objective": "binary:logistic", "max_depth": 3, "seed": 0},
                      xgb.QuantileDMatrix(x, label=y, enable_categorical=True), 20)
    before = x.copy()
    table = boosting.permutation_importance(model, x, y, metrics.roc_auc, True, n_repeats=2)
    assert table.iloc[0]["feature"] == "x_useful" and table.iloc[0]["importance"] > 0.3
    assert table.set_index("feature").loc["x_noise", "importance"] < 0.02
    pd.testing.assert_frame_equal(x, before)                # the input table is unchanged
    assert isinstance(x["x_cat"].dtype, pd.CategoricalDtype)
