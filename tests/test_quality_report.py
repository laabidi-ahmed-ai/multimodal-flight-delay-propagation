"""Tests of src/transform/quality_report.py on small hand-made files in a temporary folder, plus
one data test: the published report names the airports of the real skipped_airports.txt.
"""
import json
import re

import pandas as pd
import pytest

from src.ingest.utils import load_config
from src.transform import load
from src.transform import quality_report as qr
from src.transform.schemas import GOLD_COLUMNS
from src.transform.silver_io import connect

GOLD_LOGS = {"2025-07": {
    "o_metar_skipped_failed": 5, "o_metar_extra_age_min": {"p50": 60.0, "p100": 120.0},
    "d_metar_skipped_failed": 7, "d_metar_extra_age_min": {"p50": 58.0, "p100": 300.0}}}
AIRPORT_LINE = re.compile(r"\*\*Airports outside the radar composite\*\* \((\d+)\): (.*?) \(Alaska")


def fake_data(folder, reports: dict[str, list[str]], skipped=("SJU", "ANC", "HNL")) -> dict:
    """The files known_gaps reads, with these METAR times per station. Returns the config."""
    crops = folder / "raw" / "radar_crops"
    logs = folder / "silver" / "_logs"
    metar = folder / "silver" / "metar"
    for path in (crops, logs, metar):
        path.mkdir(parents=True)
    (crops / "skipped_airports.txt").write_text("\n".join(skipped), encoding="utf-8")
    (crops / "missing_files.txt").write_text("n0q_202604012000.png\n", encoding="utf-8")
    (logs / "taf_KYUM.json").write_text(json.dumps({"station": "YUM", "rows_in": 0}),
                                        encoding="utf-8")
    for station, times in reports.items():
        pd.DataFrame({"station": station, "valid": pd.to_datetime(times, utc=True),
                      "parse_ok": True, "metar": f"K{station} 00000KT"}
                     ).to_parquet(metar / f"{station}.parquet", index=False)
    (logs / "metar_ROW.json").write_text(json.dumps(
        {"station": "ROW", "first_valid": "2023-12-30", "last_valid": "2026-10-15"}),
        encoding="utf-8")
    return {"data_dir": str(folder), "radar": {"product": "n0q"}}


def table_rows(text: str, header: str) -> list[list[str]]:
    """The cells of the Markdown table that starts with this header line."""
    lines = text.split(header + "\n", 1)[1].splitlines()[1:]      # [1:] drops the |---| line
    end = next((i for i, line in enumerate(lines) if not line.startswith("|")), len(lines))
    return [[cell.strip() for cell in line.strip("|").split("|")] for line in lines[:end]]


def test_airports_outside_the_radar_and_the_metar_table(tmp_path):
    cfg = fake_data(tmp_path, {"ATL": ["2025-07-01", "2025-07-02"]})
    text = qr.known_gaps(connect(), cfg, GOLD_LOGS)
    count, airports = AIRPORT_LINE.search(text).groups()
    assert (count, airports) == ("3", "ANC, HNL, SJU")
    header = "| month | side | flights | extra age, median (min) | extra age, max (min) |"
    assert table_rows(text, header) == [["2025-07", "o", "5", "60.00", "120.00"],
                                        ["2025-07", "d", "7", "58.00", "300.00"]]


def test_every_metar_gap_is_listed_in_a_fixed_order(tmp_path):
    """31 gaps: one of 20 days, then 30 of 10 days ordered by station, then start date. A silence
    of exactly 7 days is not a gap."""
    ten_days_twice = ["2025-03-01", "2025-03-11", "2025-03-21"]
    stations = [f"S{i:02d}" for i in range(15)]
    reports = {s: ten_days_twice for s in reversed(stations)}
    reports |= {"ZZZ": ["2025-01-01", "2025-01-21"], "AAA": ["2025-01-01", "2025-01-08"]}
    cfg = fake_data(tmp_path, reports)
    expected = [["ZZZ", "2025-01-01", "2025-01-21", "20.00"]]
    for s in stations:
        expected += [[s, "2025-03-01", "2025-03-11", "10.00"],
                     [s, "2025-03-11", "2025-03-21", "10.00"]]
    for _ in range(5):
        text = qr.known_gaps(connect(), cfg, GOLD_LOGS)
        assert table_rows(text, "| station | silent_from | back_on | days |") == expected


def test_splits_are_always_in_time_order(tmp_path):
    inputs = [name for name, _kind, _rule in GOLD_COLUMNS if name.startswith("x_")]
    gold = pd.DataFrame({"id_split": ["test"] * 3 + ["validation"] + ["train"] * 2,
                         "label_ok": True, **dict.fromkeys(inputs, 1.0)})
    gold.to_parquet(tmp_path / "gold.parquet", index=False)
    text = qr.missing_values(connect(), f"read_parquet('{(tmp_path / 'gold.parquet').as_posix()}')")
    assert "(train: 2, validation: 1, test: 3)" in text
    assert "| input | train | validation | test |" in text


@pytest.mark.data
def test_published_report_names_the_real_airports():
    cfg = load_config()
    airports = sorted(load.radar_skipped_airports(cfg))
    if not airports:
        pytest.skip("skipped_airports.txt not on this machine")
    count, listed = AIRPORT_LINE.search(qr.REPORT.read_text(encoding="utf-8")).groups()
    assert listed.split(", ") == airports
    assert int(count) == len(airports)
