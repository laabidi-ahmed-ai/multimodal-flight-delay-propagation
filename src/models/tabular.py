"""Gold x_ inputs -> numbers a neural network can use (Phase 3, step 3.1). Fitted on TRAINING
rows only (Golden rule 4), then applied unchanged to any other rows.

XGBoost handles NaN and categories itself; a network needs them spelled out:
- text inputs (airline, airports, previous-leg status, TAF kinds) -> integer codes for an
  embedding table. The levels come from the training rows (data.fit_categories). Code 0 =
  a level never seen in training ("unseen": a zero vector the network cannot learn, so an
  unseen airport means "nothing known"), code 1 = missing (a real situation seen in training,
  e.g. no TAF -> no TAF kind), codes 2.. = the training levels in sorted order.
- NaN that means "none" (gust and ceiling inputs: no gust / no ceiling, NAN_MEANS_NONE) -> a
  0/1 "<col>__reported" column + a fill value: gust 0 (no gust), ceiling the highest training
  ceiling (no ceiling = above every reported one).
- any other NaN (input not known: no previous leg, no METAR, no radar ...) -> a 0/1
  "<col>__missing" column + the training median. Which columns get it follows the Gold column
  spec (kind ending with '?' = may be missing), not the data, so a NaN that appears only in
  validation still gets its flag.
- every number is clipped to its training [0.1 %, 99.9 %] range (a 1,000-minute delay would
  otherwise dominate the scale), then standardised with the training mean / standard
  deviation. 0/1 flags are not scaled.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from src.models import data
from src.transform.schemas import GOLD_COLUMNS

UNSEEN, MISSING, FIRST_LEVEL = 0, 1, 2
CLIP_Q = (0.001, 0.999)
NULLABLE = {name for name, kind, _ in GOLD_COLUMNS if kind.endswith("?")}


def nan_means_none(column: str) -> bool:
    """Gust and ceiling inputs: NaN = no gust / no ceiling (same list as Phase 2 inputs.json
    key nan_means_none)."""
    return "gust" in column or "ceiling" in column


@dataclass
class TabularPrep:
    """The fitted preprocessing of one model (everything learned from training rows)."""
    numeric: list[str] = field(default_factory=list)       # number / yes-no inputs, in order
    categorical: list[str] = field(default_factory=list)
    levels: dict[str, list[str]] = field(default_factory=dict)
    reported: list[str] = field(default_factory=list)      # NAN_MEANS_NONE columns
    missing: list[str] = field(default_factory=list)       # other nullable columns
    fill: dict[str, float] = field(default_factory=dict)
    clip: dict[str, list[float]] = field(default_factory=dict)
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)

    # ---- fitting --------------------------------------------------------------------------------

    @classmethod
    def fit(cls, train: pd.DataFrame, features: list[str]) -> TabularPrep:
        """Learn levels, fill values, clip ranges and scales from TRAINING rows."""
        data.check_inputs(features)
        prep = cls(categorical=[c for c in features if c in data.CATEGORICAL],
                   numeric=[c for c in features if c not in data.CATEGORICAL])
        prep.levels = data.fit_categories(train, prep.categorical)
        for col in prep.numeric:
            values = train[col].to_numpy(dtype="float64")
            given = values[~np.isnan(values)]
            if nan_means_none(col):
                prep.reported.append(col)
                top = float(given.max()) if len(given) else 0.0
                prep.fill[col] = top if "ceiling" in col else 0.0
            else:
                if col in NULLABLE:
                    prep.missing.append(col)
                prep.fill[col] = float(np.median(given)) if len(given) else 0.0
            filled = np.where(np.isnan(values), prep.fill[col], values)
            low, high = np.quantile(filled, CLIP_Q) if len(filled) else (0.0, 0.0)
            prep.clip[col] = [float(low), float(high)]
            clipped = np.clip(filled, low, high)
            prep.mean[col] = float(clipped.mean()) if len(clipped) else 0.0
            std = float(clipped.std()) if len(clipped) else 0.0
            prep.std[col] = std if std > 0 else 1.0
        return prep

    # ---- applying -------------------------------------------------------------------------------

    @property
    def numeric_names(self) -> list[str]:
        """Column names of the numeric matrix: scaled inputs, then the 0/1 flags."""
        return (list(self.numeric) + [f"{c}__reported" for c in self.reported]
                + [f"{c}__missing" for c in self.missing])

    @property
    def cardinalities(self) -> list[int]:
        """Size of each embedding table: unseen + missing + training levels."""
        return [FIRST_LEVEL + len(self.levels[c]) for c in self.categorical]

    def numbers(self, rows: pd.DataFrame) -> np.ndarray:
        """(rows, len(numeric_names)) float32: filled, clipped, standardised inputs + flags."""
        out = np.empty((len(rows), len(self.numeric_names)), dtype=np.float32)
        for j, col in enumerate(self.numeric):
            values = rows[col].to_numpy(dtype="float64")
            low, high = self.clip[col]
            filled = np.clip(np.where(np.isnan(values), self.fill[col], values), low, high)
            out[:, j] = (filled - self.mean[col]) / self.std[col]
        j = len(self.numeric)
        for col in self.reported:
            out[:, j] = rows[col].notna().to_numpy(dtype=np.float32)
            j += 1
        for col in self.missing:
            out[:, j] = rows[col].isna().to_numpy(dtype=np.float32)
            j += 1
        return out

    def codes(self, rows: pd.DataFrame) -> np.ndarray:
        """(rows, len(categorical)) int64: 0 unseen, 1 missing, 2.. training levels."""
        out = np.empty((len(rows), len(self.categorical)), dtype=np.int64)
        for j, col in enumerate(self.categorical):
            series = rows[col]
            # position in the training levels; -1 = missing or not a training level
            position = pd.Index(self.levels[col]).get_indexer(
                series.astype("object").where(series.notna(), None)).astype(np.int64)
            out[:, j] = np.where(series.isna().to_numpy(), MISSING,
                                 np.where(position < 0, UNSEEN, position + FIRST_LEVEL))
        return out

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, values: dict) -> TabularPrep:
        return cls(**values)
