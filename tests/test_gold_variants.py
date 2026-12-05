"""Gold copies built for a check (build_gold --chain-hours / --gold-dir; src/models/data.py
variant; training command --gold-dir): the real Gold folder is protected, build_gold and
data.py agree on the folder, the Gold version follows the folder actually read, and the chain
threshold really decides the links.

Hand-made inputs only (pytest tmp folders): CI can run them, no data_dir is read.
"""
import pandas as pd
import pytest

from src.features.rotation import link_rules_at_t_pred
from src.models import data
from src.transform import build_gold, gold

SPLIT = {"train": ["2024-01-01", "2025-12-31"], "validation": ["2026-01-01", "2026-02-28"],
         "test": ["2026-03-01", "2026-10-27"]}


def _cfg(tmp_path, hours=4) -> dict:
    return {"data_dir": str(tmp_path), "chain_break_ground_time_hours": hours, "split": SPLIT}


def _write_month(cfg, month, variant, hours, values=(1, 2)) -> None:
    """A tiny Gold month file (2 rows, the 2nd not label_ok) + its build log, written with
    build_gold's own path functions."""
    pd.DataFrame({"label_ok": [True, False], "id_split": "train", "x_month": list(values)}) \
        .to_parquet(build_gold.gold_path(cfg, month, variant))
    build_gold.write_gold_log(cfg, month, {"chain_break_ground_time_hours": hours}, variant)


def test_real_gold_refuses_another_chain_threshold(tmp_path, monkeypatch):
    cfg = _cfg(tmp_path)
    with pytest.raises(ValueError, match="refused for the real Gold"):
        build_gold.build_config(cfg, 24)
    # the command line stops before anything is read or written
    monkeypatch.setattr(build_gold, "load_config", lambda: cfg)
    with pytest.raises(ValueError, match="refused for the real Gold"):
        build_gold.main(["--chain-hours", "24", "--force"])
    assert not (tmp_path / "gold").exists() and not (tmp_path / "gold_variants").exists()
    # allowed: the config's own threshold anywhere, another threshold into a copy
    assert build_gold.build_config(cfg, 4) is cfg and build_gold.build_config(cfg, None) is cfg
    copy_cfg = build_gold.build_config(cfg, 24.0, "chain_24h")
    assert copy_cfg["chain_break_ground_time_hours"] == 24             # logged as 24, not 24.0
    assert cfg["chain_break_ground_time_hours"] == 4                   # the config is unchanged


def test_one_gold_folder_never_mixes_two_thresholds(tmp_path):
    cfg = _cfg(tmp_path)
    _write_month(cfg, "2025-07", "chain_24h", 24)
    build_gold.check_existing_threshold(build_gold.build_config(cfg, 24, "chain_24h"),
                                        "2025-07", "chain_24h")          # same threshold: ok
    with pytest.raises(ValueError, match="rebuild it with --force"):
        build_gold.check_existing_threshold(cfg, "2025-07", "chain_24h")  # a 4 h build
    _write_month(cfg, "2025-08", "chain_24h", 4)
    with pytest.raises(ValueError, match="mixes chain thresholds"):
        data.gold_chain_hours(cfg, "chain_24h")


def test_gold_dir_writes_and_reads_the_variant_folder(tmp_path):
    cfg = _cfg(tmp_path)
    copy = tmp_path / "gold_variants" / "chain_24h"
    assert build_gold.gold_path(cfg, "2025-07", "chain_24h") \
        == data.gold_file(cfg, "2025-07", "chain_24h") == copy / "gold_2025_07.parquet"
    assert build_gold.gold_path(cfg, "2025-07") == data.gold_file(cfg, "2025-07") \
        == tmp_path / "gold" / "gold_2025_07.parquet"
    _write_month(cfg, "2025-07", "chain_24h", 24)
    assert (copy / "_logs" / "gold_2025_07.json").exists()
    assert data.gold_months_on_disk(cfg, "chain_24h") == ["2025-07"]
    assert data.gold_months_on_disk(cfg) == []                  # the real Gold holds nothing
    rows = data.read_label_ok(cfg, "2025-07", "2025-07", ["x_month"], variant="chain_24h")
    assert rows["x_month"].tolist() == [1.0]                     # label_ok rows only
    with pytest.raises(FileNotFoundError, match="gold_variants/other"):
        data.read_label_ok(cfg, "2025-07", "2025-07", ["x_month"], variant="other")
    with pytest.raises(data.TestSetLocked):                      # same lock in every folder
        data.read_label_ok(cfg, "2026-03", "2026-03", ["x_month"], variant="chain_24h")
    for bad in ["../gold", "a/b", "a\\b", "", "..", "x y"]:
        with pytest.raises(ValueError, match="plain folder name"):
            gold.gold_root(cfg, bad)


def test_gold_version_changes_with_the_folder(tmp_path):
    cfg = _cfg(tmp_path)
    _write_month(cfg, "2025-07", None, 4, values=(1, 2))
    _write_month(cfg, "2025-07", "chain_24h", 24, values=(1, 3))
    real, copy = data.gold_version(cfg), data.gold_version(cfg, "chain_24h")
    assert real["gold_sha256"] != copy["gold_sha256"]
    assert (real["gold_dir"], copy["gold_dir"]) == ("gold", "gold_variants/chain_24h")
    assert (real["chain_break_ground_time_hours"], copy["chain_break_ground_time_hours"]) \
        == (4, 24)
    assert real["gold_rows_train"] == copy["gold_rows_train"] == 2
    # a real Gold log written before the threshold was logged -> the config's value (build_gold
    # always builds the real Gold with it); a copy must log its threshold
    build_gold.write_gold_log(cfg, "2025-07", {}, None)
    assert data.gold_chain_hours(cfg) == 4
    build_gold.write_gold_log(cfg, "2025-07", {}, "chain_24h")
    with pytest.raises(ValueError, match="no chain_break_ground_time_hours"):
        data.gold_chain_hours(cfg, "chain_24h")


def test_six_hour_ground_time_depends_on_the_threshold():
    """6 h on the ground at the same airport: a valid link with 24 h, a broken one with 4 h."""
    utc = lambda text: pd.Timestamp(text, tz="UTC")              # noqa: E731
    prev = {"OriginAirportID": 1, "DestAirportID": 2, "Cancelled": 0, "Diverted": 0,
            "sched_dep_utc": utc("2025-07-01 10:00"), "sched_arr_utc": utc("2025-07-01 12:00")}
    leg = {"OriginAirportID": 2, "DestAirportID": 3, "Cancelled": 0, "Diverted": 0,
           "sched_dep_utc": utc("2025-07-01 18:00"), "sched_arr_utc": utc("2025-07-01 20:00")}
    with_4 = link_rules_at_t_pred(prev, leg, threshold_h=4)
    with_24 = link_rules_at_t_pred(prev, leg, threshold_h=24)
    assert with_4["ground_h"] == with_24["ground_h"] == 6.0
    assert with_4["ground_too_long"] and not with_4["valid"]
    assert not with_24["ground_too_long"] and with_24["valid"]
