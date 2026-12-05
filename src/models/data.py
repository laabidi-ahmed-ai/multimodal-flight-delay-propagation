"""What the Phase 2 models may read from Gold, and nothing else.

Rules (docs/project_plan.md §9, §21, §23):
- Inputs = the Gold x_ columns only. FEATURES is an explicit allowlist built from the Gold
  column spec (gold.input_columns); check_inputs() refuses a label (y_), an analysis column
  (aux_), a timestamp (ts_), an identifier (id_), a BTS cause column or an actual time. The one
  exception: leak_check=True lets the two aircraft-swap columns in, for a size check that is
  never a candidate model (LEAK_CHECK_COLUMNS).
- Time split only (config split). The test split is locked: load_split("test") and any read of
  a test month raise TestSetLocked unless allow_test=True, which nothing in Phase 2 passes.
- Memory: only the needed columns of the needed months, only label_ok rows, numbers as float32.
- Categories: the levels of the text inputs come from the training rows only; a level never
  seen in training becomes missing (NaN), like an unknown value.
- Constant inputs: an input with a single value in the training rows is dropped (and logged).
- Gold folder: the real <data_dir>/gold/ by default; variant="NAME" reads a Gold copy built for
  a check (<data_dir>/gold_variants/NAME/). The path comes from gold.gold_root, the same
  function build_gold writes with.

Missing values: XGBoost handles NaN natively. NaN does not always mean "unknown": in the gust
and ceiling inputs it means "no gust" / "no ceiling", so the neural models encode it
explicitly (a 0/1 "reported" input next to a filled value), never with a plain mean fill.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.transform.gold import gold_folder_label, gold_root, input_columns
from src.transform.schemas import GOLD_COLUMNS
from src.transform.silver_io import months_between

SPLITS = ("train", "validation", "test")

# ---- the input allowlist ------------------------------------------------------------------------

FEATURES: tuple[str, ...] = tuple(input_columns([name for name, _kind, _rule in GOLD_COLUMNS]))
# the text inputs (airline, airports, previous-leg status, TAF kinds): categories for XGBoost
CATEGORICAL: tuple[str, ...] = tuple(name for name, kind, _rule in GOLD_COLUMNS
                                     if name in FEATURES and kind.startswith("text"))
LABELS = ("y_dep_delay", "y_dep_del15", "y_next_dep_delay", "y_next_dep_del15")
LABEL_FILTERS = ("label_ok", "next_label_ok")
# identifiers and analysis columns read with the rows: never inputs (used to group the metrics
# and to save the predictions)
META = ("id_flight_key", "id_split", "id_date", "id_origin", "aux_origin_storm_day",
        "aux_event_day")
# aircraft-swap details (docs/project_plan.md section 23): analysis only. Allowed as inputs ONLY
# in the leak-check size run, which is never a candidate model.
LEAK_CHECK_COLUMNS = ("aux_prev_break_reason_sched", "aux_buffer_min_sched")
WEATHER_PREFIXES = ("x_o_", "x_d_")      # METAR, TAF and radar inputs of origin / destination
FORBIDDEN_PREFIXES = ("y_", "aux_", "ts_", "id_")
# BTS columns known only after the flight (causes, actual times, outcome): never inputs,
# whatever their prefix. Compared without "_" and without case: "Taxi_Out" -> "taxiout".
FORBIDDEN_WORDS = ("carrierdelay", "weatherdelay", "nasdelay", "securitydelay",
                   "lateaircraftdelay", "deptime", "arrtime", "taxiout", "taxiin", "wheelsoff",
                   "wheelson", "actualelapsed", "airtime", "cancel", "divert")


class TestSetLocked(RuntimeError):
    """Raised when code tries to read the test split before Phase 4."""

    __test__ = False          # not a pytest test class (its name starts with "Test")


def check_inputs(columns, *, leak_check: bool = False) -> list[str]:
    """Return the columns as a list if every one may be a model input; raise ValueError
    otherwise. leak_check=True also accepts the two LEAK_CHECK_COLUMNS (size check only)."""
    for col in columns:
        if leak_check and col in LEAK_CHECK_COLUMNS:
            continue
        squashed = col.replace("_", "").lower()
        if (not col.startswith("x_") or col.startswith(FORBIDDEN_PREFIXES)
                or any(word in squashed for word in FORBIDDEN_WORDS)):
            raise ValueError(f"{col!r} may not be a model input (inputs are x_ columns only; "
                             "labels, aux_, ts_, id_, causes and actual times never are)")
    return list(columns)


check_inputs(FEATURES)       # the allowlist itself must pass, every time this module loads


# ---- split windows and Gold files ---------------------------------------------------------------

def split_window(cfg: dict, split: str) -> tuple[pd.Timestamp, pd.Timestamp]:
    """First and last day of a split (config split)."""
    first, last = cfg["split"][split]
    return pd.Timestamp(first), pd.Timestamp(last)


def split_months(cfg: dict, split: str) -> list[str]:
    """The months ('YYYY-MM') a split touches."""
    first, last = split_window(cfg, split)
    return months_between(f"{first:%Y-%m}", f"{last:%Y-%m}")


def split_of_month(cfg: dict) -> dict[str, str]:
    """{month: split}. Every month must belong to ONE split (the config windows start on the
    1st of a month), so that a Gold month file never mixes two splits."""
    out: dict[str, str] = {}
    for split in SPLITS:
        for month in split_months(cfg, split):
            if month in out:
                raise ValueError(f"month {month} is in two splits: fix config split")
            out[month] = split
    return out


def gold_file(cfg: dict, month: str, variant: str | None = None) -> Path:
    """One Gold month file of the real Gold (variant None) or of a Gold copy."""
    return gold_root(cfg, variant) / f"gold_{month.replace('-', '_')}.parquet"


def gold_months_on_disk(cfg: dict, variant: str | None = None) -> list[str]:
    files = sorted(gold_root(cfg, variant).glob("gold_????_??.parquet"))
    return [f"{p.stem[5:9]}-{p.stem[10:12]}" for p in files]


def gold_chain_hours(cfg: dict, variant: str | None = None):
    """The chain threshold a Gold folder was built with, read from its build logs.

    Every month of the folder must say the same (ValueError otherwise). Logs without the key are
    accepted for the real Gold only, which is always built with config.yaml's threshold; a copy
    must log it.
    """
    key = "chain_break_ground_time_hours"
    values = set()
    for month in gold_months_on_disk(cfg, variant):
        path = gold_root(cfg, variant) / "_logs" / f"gold_{month.replace('-', '_')}.json"
        log = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if key in log:
            values.add(log[key])
        elif variant is None:
            values.add(cfg[key])
        else:
            raise ValueError(f"{path}: no {key} in the build log of a Gold copy "
                             "(rebuild it with build_gold --gold-dir)")
    if len(values) > 1:
        raise ValueError(f"{gold_folder_label(variant)} mixes chain thresholds "
                         f"{sorted(values)}: rebuild it with one threshold (--force)")
    return values.pop() if values else None


def check_not_test(cfg: dict, months, allow_test: bool = False) -> None:
    """Raise TestSetLocked if a month of the test split is asked for (and not allowed)."""
    locked = sorted(set(months) & set(split_months(cfg, "test")))
    if locked and not allow_test:
        raise TestSetLocked(f"the test split is locked until Phase 4 (months asked: "
                            f"{', '.join(locked)}). Phase 2 uses train and validation only.")


# ---- reading rows -------------------------------------------------------------------------------

def _is_text(arrow_type: pa.DataType) -> bool:
    return (pa.types.is_string(arrow_type) or pa.types.is_large_string(arrow_type)
            or pa.types.is_string_view(arrow_type))


def _to_pandas(table: pa.Table) -> pd.DataFrame:
    """Arrow table -> pandas, column by column: numbers and yes/no as float32 (NaN = missing;
    an Arrow boolean with nulls would otherwise become a slow 'object' column), text inputs as
    categories, the identifiers as they are."""
    out = {}
    for name in table.column_names:
        col = table.column(name)
        if _is_text(col.type):
            series = col.to_pandas()
            keep_text = name in ("id_flight_key", "aux_event_day")
            out[name] = series if keep_text else series.astype("category")
        elif pa.types.is_timestamp(col.type) or pa.types.is_date(col.type):
            out[name] = col.to_pandas()
        elif name in LABEL_FILTERS or name == "aux_origin_storm_day":
            out[name] = col.to_pandas().astype(bool)
        else:
            out[name] = pc.cast(col, pa.float32()).to_numpy(zero_copy_only=False)
    return pd.DataFrame(out)


def read_label_ok(cfg: dict, start: str, end: str, columns, *, allow_test: bool = False,
                  variant: str | None = None) -> pd.DataFrame:
    """The label_ok rows of the Gold months start..end ('YYYY-MM', both included), `columns`
    only, from the real Gold or a copy (variant). Same test lock as every read."""
    months = months_between(start, end)
    check_not_test(cfg, months, allow_test)
    files = [gold_file(cfg, m, variant) for m in months]
    missing = [f.name for f in files if not f.exists()]
    if missing:
        raise FileNotFoundError(f"Gold months missing in {gold_folder_label(variant)}: "
                                f"{', '.join(missing)} "
                                "(build them with python -m src.transform.build_gold)")
    table = pq.read_table([str(f) for f in files], columns=list(columns),
                          filters=[("label_ok", "=", True)])
    rows = _to_pandas(table)
    if not allow_test and "id_split" in rows and rows["id_split"].eq("test").any():
        raise TestSetLocked("test rows found in a Phase 2 read")      # belt and braces
    return rows


def load_rows(cfg: dict, start: str, end: str, *, allow_test: bool = False,
              leak_check: bool = False, variant: str | None = None) -> pd.DataFrame:
    """The label_ok rows of the Gold months start..end ('YYYY-MM', both included): FEATURES,
    labels, label filters and META only (+ LEAK_CHECK_COLUMNS with leak_check=True)."""
    columns = [*FEATURES, *LABELS, *LABEL_FILTERS, *META,
               *(LEAK_CHECK_COLUMNS if leak_check else ())]
    return read_label_ok(cfg, start, end, columns, allow_test=allow_test, variant=variant)


def load_split(split: str, cfg: dict, *, allow_test: bool = False,
               leak_check: bool = False, variant: str | None = None) -> pd.DataFrame:
    """The label_ok rows of one split ('train', 'validation'; 'test' raises unless
    allow_test=True: locked until Phase 4)."""
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    if split == "test" and not allow_test:
        raise TestSetLocked("the test split is locked until Phase 4: load_split('test') needs "
                            "allow_test=True, and nothing in Phase 2 passes it")
    months = split_months(cfg, split)
    rows = load_rows(cfg, months[0], months[-1], allow_test=allow_test, leak_check=leak_check,
                     variant=variant)
    return rows[rows["id_split"].eq(split)].reset_index(drop=True)


# ---- categories, constant inputs, the final input list ------------------------------------------

def fit_categories(train: pd.DataFrame, columns=None) -> dict[str, list[str]]:
    """Levels of every text input, from the TRAINING rows only (sorted, missing excluded)."""
    columns = [c for c in (columns or CATEGORICAL) if c in train.columns]
    return {c: sorted(str(v) for v in train[c].dropna().unique()) for c in columns}


def apply_categories(rows: pd.DataFrame, levels: dict[str, list[str]]) -> pd.DataFrame:
    """Text inputs -> categories with the training levels, in the same order everywhere (so the
    codes mean the same thing in train and validation); an unseen level becomes NaN."""
    out = rows.copy(deep=False)
    for col, values in levels.items():
        if col in out.columns:
            series = out[col]
            if not isinstance(series.dtype, pd.CategoricalDtype):
                series = series.astype("category")
            out[col] = series.cat.set_categories(values)
    return out


def unseen_levels(rows: pd.DataFrame, levels: dict[str, list[str]]) -> dict[str, list[str]]:
    """{column: values present in `rows` but not in the training levels} (they become NaN)."""
    out = {}
    for col, values in levels.items():
        if col in rows.columns:
            extra = sorted(set(map(str, rows[col].dropna().unique())) - set(values))
            if extra:
                out[col] = extra
    return out


def constant_inputs(train: pd.DataFrame, columns=FEATURES) -> list[str]:
    """Inputs with a single value (missing counts as a value) in the training rows."""
    return [c for c in columns if c in train.columns and train[c].nunique(dropna=False) <= 1]


def model_features(train: pd.DataFrame, *, drop_weather: bool = False, drop=(),
                   leak_check: bool = False) -> tuple[list[str], list[str]]:
    """(inputs of a model, constant inputs dropped). drop_weather removes every x_o_ / x_d_
    input (METAR, TAF, radar); `drop` removes named inputs (e.g. x_dest); leak_check adds the
    two aircraft-swap columns (size check only)."""
    constant = constant_inputs(train)
    features = [c for c in FEATURES if c not in constant and c not in drop
                and not (drop_weather and c.startswith(WEATHER_PREFIXES))]
    if leak_check:
        features += list(LEAK_CHECK_COLUMNS)
    return check_inputs(features, leak_check=leak_check), constant


def sample_index(n_rows: int, frac: float, seed: int) -> np.ndarray:
    """Sorted positions of a fixed random sample of frac * n_rows rows (same seed -> same rows)."""
    if frac >= 1:
        return np.arange(n_rows)
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(n_rows, size=int(round(frac * n_rows)), replace=False))


# ---- the Gold version logged with every run -----------------------------------------------------

def gold_version(cfg: dict, variant: str | None = None) -> dict:
    """Rows per split (Parquet footers: no row is read) and a SHA-256 of the bytes of every
    month file of the Gold folder actually read (the real Gold, or the copy `variant`), so a
    run always says which Gold it was trained on; + the folder and its chain threshold (from
    its build logs, gold_chain_hours)."""
    split_of = split_of_month(cfg)
    rows = dict.fromkeys(SPLITS, 0)
    digest = hashlib.sha256()
    months = gold_months_on_disk(cfg, variant)
    for month in months:
        path = gold_file(cfg, month, variant)
        rows[split_of[month]] += pq.ParquetFile(path).metadata.num_rows
        digest.update(path.name.encode())
        with open(path, "rb") as fh:
            for chunk in iter(lambda fh=fh: fh.read(1 << 22), b""):
                digest.update(chunk)
    return {"gold_months": len(months), "gold_first_month": months[0] if months else None,
            "gold_last_month": months[-1] if months else None,
            **{f"gold_rows_{s}": rows[s] for s in SPLITS},
            "gold_sha256": digest.hexdigest()[:16], "gold_dir": gold_folder_label(variant),
            "chain_break_ground_time_hours": gold_chain_hours(cfg, variant)}
