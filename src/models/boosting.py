"""XGBoost models of Phase 2: the tasks, the small settings search, training, importance.

- Three tasks (TASKS): the departure delay in minutes (objective reg:absoluteerror, so the model
  predicts the MEDIAN delay of flights like this one), late >= 15 min yes / no
  (binary:logistic, a probability), and the next leg's delay (propagation, absolute error too).
- Training: tree_method "hist", the text inputs as native categories (enable_categorical).
  With an evaluation set, early stopping on it; callers pass VALIDATION only. Without one, a
  fixed number of trees (taken from an earlier run).
- The search (SEARCH): 6 settings = 3 ways to handle x_dest (about 300 destination airports,
  a category that can overfit) x 2 tree depths. Run on a fixed sample of the training rows; the
  best setting of each task is then retrained on ALL training rows.
- Importance: permutation on the evaluation rows (how much the score drops when one input is
  shuffled). Gain importance is kept next to it to show why it misleads for x_dest (a category
  with many levels gets many splits and a high gain even when it does not help on new data).
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
import pandas as pd
import xgboost as xgb

SEED = 2026
MAX_ROUNDS = 3000            # upper limit of trees; early stopping ends long before
EARLY_STOP_ROUNDS = 50       # stop when the validation score has not improved for 50 trees
N_THREADS = os.cpu_count() or 1


@dataclass(frozen=True)
class Task:
    label: str               # the Gold label column
    objective: str           # XGBoost objective
    metric: str              # validation metric used for early stopping and for the choice
    maximize: bool           # True when a higher metric is better
    min_delta: float         # an improvement smaller than this does not count (early stopping)
    rows: str                # the label filter that selects the rows of this task


TASKS = {
    "delay": Task("y_dep_delay", "reg:absoluteerror", "mae", False, 0.01, "label_ok"),
    "late15": Task("y_dep_del15", "binary:logistic", "auc", True, 1e-4, "label_ok"),
    "next_delay": Task("y_next_dep_delay", "reg:absoluteerror", "mae", False, 0.01,
                       "next_label_ok"),
}

BASE_PARAMS = {
    "tree_method": "hist", "learning_rate": 0.1, "max_depth": 8, "min_child_weight": 1,
    "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1.0, "max_bin": 256,
    "max_cat_threshold": 64, "seed": SEED,
}
# How x_dest enters the model. "regularised": a split may put at most 16 destinations on one
# side, and a leaf needs a larger total weight (fewer splits that fit a handful of flights).
X_DEST_VARIANTS = {
    "plain": {},
    "regularised": {"max_cat_threshold": 16, "min_child_weight": 50},
    "dropped": {},
}
SEARCH = [{"name": f"{letter}{depth}", "x_dest": variant, "max_depth": depth}
          for depth in (8, 10)
          for letter, variant in zip("ABC", X_DEST_VARIANTS, strict=True)]


def setting_params(setting: dict) -> dict:
    """XGBoost parameters of one setting: the saved ones when the setting comes from an earlier
    run (settings.json), else BASE_PARAMS + its depth + its x_dest variant."""
    if "params" in setting:
        return dict(setting["params"])
    return {**BASE_PARAMS, "max_depth": setting["max_depth"],
            **X_DEST_VARIANTS[setting["x_dest"]]}


def setting_features(features: list[str], setting: dict) -> list[str]:
    """The inputs of a setting: x_dest removed for the 'dropped' variant."""
    return [f for f in features if not (setting["x_dest"] == "dropped" and f == "x_dest")]


def full_params(params: dict, task: Task) -> dict:
    return {**params, "objective": task.objective, "eval_metric": task.metric,
            "nthread": N_THREADS}


def fit(train_x: pd.DataFrame, train_y, task: Task, params: dict, *,
        eval_x: pd.DataFrame | None = None, eval_y=None,
        n_rounds: int | None = None) -> xgb.Booster:
    """Train one model. With eval_x / eval_y (validation only): early stopping on the task
    metric, the model is cut at its best tree count. Without: exactly n_rounds trees."""
    full = full_params(params, task)
    # QuantileDMatrix stores each value as a bin number (1-2 bytes) instead of a float:
    # less memory than a DMatrix for millions of rows. The evaluation matrix reuses the
    # training bins (ref=...), as the model will see them.
    dtrain = xgb.QuantileDMatrix(train_x, label=np.asarray(train_y, dtype="float32"),
                                 enable_categorical=True, max_bin=full["max_bin"])
    if eval_x is None:
        if not n_rounds:
            raise ValueError("without an evaluation set, n_rounds is required")
        return xgb.train(full, dtrain, num_boost_round=int(n_rounds))
    return train_early_stopping(dtrain, eval_x, eval_y, task, full)


def train_early_stopping(dtrain: xgb.QuantileDMatrix, eval_x: pd.DataFrame, eval_y,
                         task: Task, full: dict) -> xgb.Booster:
    """Boost on dtrain with early stopping on the evaluation rows (validation only)."""
    deval = xgb.QuantileDMatrix(eval_x, label=np.asarray(eval_y, dtype="float32"),
                                enable_categorical=True, ref=dtrain)
    stop = xgb.callback.EarlyStopping(rounds=EARLY_STOP_ROUNDS, metric_name=task.metric,
                                      data_name="validation", maximize=task.maximize,
                                      save_best=True, min_delta=task.min_delta)
    return xgb.train(full, dtrain, num_boost_round=MAX_ROUNDS,
                     evals=[(deval, "validation")], callbacks=[stop], verbose_eval=False)


def inputs_frame(rows: pd.DataFrame, cols: list[str], extra: np.ndarray | None,
                 extra_names: list[str], idx: np.ndarray) -> pd.DataFrame:
    """The inputs of the rows idx (positions): the columns `cols` of `rows`, then the same rows
    of the float matrix `extra` as columns `extra_names`. Only these rows are copied."""
    part = rows.iloc[idx, [rows.columns.get_loc(c) for c in cols]].reset_index(drop=True)
    if extra is None:
        return part
    return pd.concat([part, pd.DataFrame(extra[idx], columns=extra_names)], axis=1)


class FrameChunks(xgb.DataIter):
    """The training matrix of a model given in row chunks, so that XGBoost never needs a full
    copy of every input at once: each chunk = inputs_frame of the chunk's rows. `index` = the
    rows used (e.g. the next_label_ok rows). Categories must have the same levels in every
    chunk (they do: the training levels are set once on the whole table)."""

    def __init__(self, rows: pd.DataFrame, cols: list[str], extra: np.ndarray | None,
                 extra_names: list[str], label: str, index: np.ndarray, chunk_rows: int):
        self.rows, self.cols, self.extra, self.extra_names = rows, cols, extra, extra_names
        self.index, self.label = index, label
        self.starts = list(range(0, len(index), chunk_rows))
        self.chunk_rows, self._next = chunk_rows, 0
        super().__init__(cache_prefix=None)            # kept in memory, not on disk

    def next(self, input_data) -> bool:
        if self._next >= len(self.starts):
            return False
        start = self.starts[self._next]
        idx = self.index[start:start + self.chunk_rows]
        y = self.rows[self.label].to_numpy(dtype="float32")[idx]
        input_data(data=inputs_frame(self.rows, self.cols, self.extra, self.extra_names, idx),
                   label=y)
        self._next += 1
        return True

    def reset(self) -> None:
        self._next = 0


def fit_chunks(chunks: FrameChunks, task: Task, params: dict, eval_x: pd.DataFrame,
               eval_y) -> xgb.Booster:
    """fit() with the training matrix built chunk by chunk (FrameChunks) and early stopping on
    the evaluation rows (validation only). The quantile bins are sketched chunk by chunk and
    merged, so a model can differ very slightly from one built from a single table."""
    full = full_params(params, task)
    dtrain = xgb.QuantileDMatrix(chunks, enable_categorical=True, max_bin=full["max_bin"])
    return train_early_stopping(dtrain, eval_x, eval_y, task, full)


def predict(model: xgb.Booster, x: pd.DataFrame) -> np.ndarray:
    """Predictions (minutes, or a probability for late15) with every tree of the model."""
    return np.asarray(model.inplace_predict(x), dtype="float64")


def n_trees(model: xgb.Booster) -> int:
    return int(model.num_boosted_rounds())


def gain_importance(model: xgb.Booster) -> dict[str, float]:
    """Average gain of the splits on each input (XGBoost's usual 'importance')."""
    return {k: float(v) for k, v in model.get_score(importance_type="gain").items()}


def permutation_importance(model: xgb.Booster, x: pd.DataFrame, y, score_fn,
                           higher_is_better: bool, *, n_repeats: int = 3,
                           seed: int = SEED) -> pd.DataFrame:
    """For each input: shuffle its values across the rows (the link to the label is broken,
    the distribution stays), score again, repeat n_repeats times. importance = how much worse
    the score gets on average (positive = the model relies on it). One row per input."""
    rng = np.random.default_rng(seed)
    base = score_fn(y, predict(model, x))
    sign = 1.0 if higher_is_better else -1.0
    rows = []
    for column in x.columns:
        shuffled = x.copy(deep=False)          # the original table is never changed
        losses = []
        for _ in range(n_repeats):
            # .array.take keeps the type (a category stays a category, no index alignment)
            shuffled[column] = x[column].array.take(rng.permutation(len(x)))
            losses.append(sign * (base - score_fn(y, predict(model, shuffled))))
        rows.append({"feature": column, "importance": float(np.mean(losses)),
                     "importance_std": float(np.std(losses))})
    return pd.DataFrame(rows).sort_values("importance", ascending=False, ignore_index=True)
