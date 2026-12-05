"""Tests of the Phase 2 data rules (src/models/data.py, src/models/train_baselines.py):
time split, locked test set, input allowlist, categories fitted on the training rows only.

Hand-made inputs only (CI can run them), except the tests marked @pytest.mark.data, which read
the real Gold files / logs (never a test row) and skip themselves without them.
"""
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
import pytest

from src.ingest.utils import load_config
from src.models import boosting, data
from src.models.train_baselines import check_windows

# a config whose data_dir does not exist: a function that tried to READ a file would fail with
# FileNotFoundError, so a TestSetLocked error proves the lock is checked before any read
CFG = {"data_dir": "Z:/no/such/folder",
       "split": {"train": ["2024-01-01", "2025-12-31"],
                 "validation": ["2026-01-01", "2026-02-28"],
                 "test": ["2026-03-01", "2026-10-27"]}}


def _gold_or_skip() -> dict:
    cfg = load_config()
    if not data.gold_months_on_disk(cfg):
        pytest.skip("no Gold files under data_dir")
    return cfg


# ---- time split ---------------------------------------------------------------------------------

def test_split_no_overlap():
    """max(train date) < min(validation date) < min(test date), and every month belongs to
    exactly one split (a Gold month file never mixes two splits)."""
    cfg = load_config()
    (train_first, train_last), (val_first, val_last), (test_first, _) = (
        data.split_window(cfg, s) for s in data.SPLITS)
    assert train_first <= train_last < val_first <= val_last < test_first
    months = data.split_of_month(cfg)
    assert max(m for m, s in months.items() if s == "train") \
        < min(m for m, s in months.items() if s == "validation") \
        < min(m for m, s in months.items() if s == "test")
    overlapping = {**CFG, "split": {**CFG["split"], "validation": ["2025-12-15", "2026-02-28"]}}
    with pytest.raises(ValueError, match="two splits"):
        data.split_of_month(overlapping)


def test_training_must_end_before_evaluation():
    with pytest.raises(ValueError, match="time split"):
        check_windows(CFG, ("2025-01", "2026-01"), ("2026-01", "2026-02"))
    with pytest.raises(ValueError, match="time split"):
        check_windows(CFG, ("2025-06", "2025-08"), ("2024-01", "2025-05"))
    assert check_windows(CFG, ("2024-01", "2025-12"), ("2026-01", "2026-02"))      # validation
    assert not check_windows(CFG, ("2024-01", "2025-05"), ("2025-06", "2025-08"))  # backtest


@pytest.mark.data
def test_gold_dates_follow_the_split():
    """On the real Gold: the dates of the train rows end before the validation rows start, and
    each month's build log holds rows of one split only (logs only: no test row is read)."""
    cfg = _gold_or_skip()
    split_of = data.split_of_month(cfg)
    for month in data.gold_months_on_disk(cfg):
        log_path = Path(cfg["data_dir"]) / "gold" / "_logs" / \
            f"gold_{month.replace('-', '_')}.json"
        log = json.loads(log_path.read_text(encoding="utf-8"))
        assert set(log["split"]) == {split_of[month]}, month
    dates = {}
    for split in ("train", "validation"):
        files = [str(data.gold_file(cfg, m)) for m in data.split_months(cfg, split)]
        days = pq.read_table(files, columns=["id_date"]).column("id_date").to_pandas()
        dates[split] = (days.min(), days.max())
    assert dates["train"][1] < dates["validation"][0]
    assert dates["validation"][1] < data.split_window(cfg, "test")[0]


# ---- the test set is locked ---------------------------------------------------------------------

def test_test_set_locked():
    with pytest.raises(data.TestSetLocked):
        data.load_split("test", CFG)
    with pytest.raises(data.TestSetLocked):
        data.load_rows(CFG, "2026-02", "2026-03")          # one test month is enough
    with pytest.raises(data.TestSetLocked):
        check_windows(CFG, ("2024-01", "2025-12"), ("2026-03", "2026-04"))
    with pytest.raises(data.TestSetLocked):
        check_windows(CFG, ("2024-01", "2026-03"), ("2026-04", "2026-05"))
    # the lock is the only barrier: with allow_test=True the read is attempted (and fails here
    # only because the folder does not exist). Nothing in Phase 2 passes allow_test.
    with pytest.raises(FileNotFoundError):
        data.load_rows(CFG, "2026-03", "2026-03", allow_test=True)


# The only files that may lift the test lock: data.py defines it; the Phase 4 part-3 code builds
# the test-month inputs (test_inputs.py) and scores the frozen models once (test_scoring.py); the
# part-4 error analysis reads the Gold test rows after the one-time marker, and never writes
# (report_errors.py; tests/test_errors.py checks it).
ALLOW_TEST_FILES = {"src/models/data.py", "src/models/test_inputs.py",
                    "src/models/test_scoring.py", "src/models/report_errors.py"}


def test_nothing_in_phase_2_passes_allow_test():
    """'allow_test=True' (with any spacing) appears in exactly ALLOW_TEST_FILES. Every other file
    of src/ and every notebook (reports read saved results only) is scanned and holds none."""
    root = Path(__file__).resolve().parents[1]
    pattern = re.compile(r"allow_test\s*=\s*True")
    files = [*(root / "src").rglob("*.py"), *(root / "notebooks").glob("*.ipynb")]
    found = {p.relative_to(root).as_posix() for p in files
             if pattern.search(p.read_text(encoding="utf-8"))}
    assert found == ALLOW_TEST_FILES
    assert len(files) > 60 and any(p.suffix == ".ipynb" for p in files)   # the scan is real
    # the scan would catch a new file, whatever its spacing
    assert pattern.search("rows = load(cfg, allow_test = True)")


# ---- inputs -------------------------------------------------------------------------------------

def test_no_forbidden_features():
    assert len(data.FEATURES) == 84 and all(f.startswith("x_") for f in data.FEATURES)
    assert data.CATEGORICAL == ("x_airline", "x_origin", "x_dest", "x_prev_status",
                                "x_o_taf_kind", "x_d_taf_kind")
    assert data.check_inputs(data.FEATURES) == list(data.FEATURES)
    for bad in ["y_dep_delay", "aux_ArrDelay", "aux_buffer_min_sched", "ts_o_metar", "id_dest",
                "label_ok", "x_LateAircraftDelay", "x_taxi_out", "x_dep_time", "x_wheels_off",
                "x_prev_cancelled", "DepTime"]:
        with pytest.raises(ValueError, match="may not be a model input"):
            data.check_inputs(["x_month", bad])
    # aux_ only in the leak-check size run, and only the two aircraft-swap columns
    assert data.check_inputs(["x_month", *data.LEAK_CHECK_COLUMNS], leak_check=True)
    with pytest.raises(ValueError):
        data.check_inputs(["x_month", "aux_ArrDelay"], leak_check=True)


def test_model_features_drop_constant_weather_and_never_aux():
    rows = pd.DataFrame({c: np.arange(4, dtype="float32") for c in data.FEATURES})
    rows["x_o_metar_ok"] = 1.0                      # constant in train -> dropped
    rows["x_o_taf_covered"] = np.nan                # all missing = one value -> dropped
    features, constant = data.model_features(rows)
    assert constant == ["x_o_metar_ok", "x_o_taf_covered"]
    assert len(features) == 82 and not any(f.startswith("aux_") for f in features)
    no_weather, _ = data.model_features(rows, drop_weather=True)
    assert not any(f.startswith(("x_o_", "x_d_")) for f in no_weather) and len(no_weather) == 24
    with_swap, _ = data.model_features(rows, leak_check=True)
    assert with_swap[-2:] == list(data.LEAK_CHECK_COLUMNS)


def test_x_dest_variants_of_the_search():
    assert len(boosting.SEARCH) == 6
    assert {s["x_dest"] for s in boosting.SEARCH} == {"plain", "regularised", "dropped"}
    features = ["x_origin", "x_dest", "x_month"]
    dropped = next(s for s in boosting.SEARCH if s["x_dest"] == "dropped")
    assert boosting.setting_features(features, dropped) == ["x_origin", "x_month"]
    regularised = next(s for s in boosting.SEARCH if s["x_dest"] == "regularised")
    assert boosting.setting_params(regularised)["max_cat_threshold"] == 16
    assert boosting.setting_params(regularised)["min_child_weight"] == 50
    saved = {**regularised, "params": {"max_depth": 3}}       # settings from an earlier run
    assert boosting.setting_params(saved) == {"max_depth": 3}


def test_categories_fitted_on_train_only():
    train = pd.DataFrame({"x_dest": pd.Series(["BOS", "ATL", "BOS", None], dtype="str"),
                          "x_airline": pd.Series(["DL", "9E", "DL", "DL"], dtype="str")})
    valid = pd.DataFrame({"x_dest": pd.Series(["ATL", "SHD", None, "BOS"], dtype="str"),
                          "x_airline": pd.Series(["DL", "DL", "AA", "DL"], dtype="str")})
    levels = data.fit_categories(train)
    assert levels == {"x_airline": ["9E", "DL"], "x_dest": ["ATL", "BOS"]}
    assert data.unseen_levels(valid, levels) == {"x_airline": ["AA"], "x_dest": ["SHD"]}
    t, v = data.apply_categories(train, levels), data.apply_categories(valid, levels)
    assert list(v["x_dest"].cat.categories) == ["ATL", "BOS"]      # validation adds nothing
    assert v["x_dest"].isna().tolist() == [False, True, True, False]   # SHD -> missing
    assert v["x_airline"].isna().tolist() == [False, False, True, False]
    # the same level has the same code in both tables
    assert t["x_dest"].cat.codes[1] == v["x_dest"].cat.codes[0]
    assert valid["x_dest"].tolist()[1] == "SHD"                    # the input is not changed


@pytest.mark.data
def test_validation_rows_load_with_train_levels():
    """The real loader reads only the allowed columns, label_ok rows, and no test row."""
    cfg = _gold_or_skip()
    rows = data.load_split("validation", cfg)
    allowed = {*data.FEATURES, *data.LABELS, *data.LABEL_FILTERS, *data.META}
    assert set(rows.columns) <= allowed
    assert rows["label_ok"].all() and rows["id_split"].eq("validation").all()
    assert len(rows) == 333_366 and rows["id_date"].nunique() == 59
