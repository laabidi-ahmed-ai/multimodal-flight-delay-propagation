"""Shared helpers of the Silver build: DuckDB connection, SQL files, Parquet files, JSON logs.

Silver = Bronze (raw files, as downloaded) cleaned: UTC times, flags, duplicates removed with a
count, text parsed into numbers. Everything is written under <data_dir>/silver/ (never inside
the repo). Set-based work runs as DuckDB SQL files in sql/silver/ (one transformation per
file); text parsing and radar pixels stay in Python (src/transform/parse_*.py, crop_radar.py).
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import duckdb
import pandas as pd

from src.ingest.utils import REPO_ROOT

SQL_DIR = REPO_ROOT / "sql" / "silver"
ALL_TIME = ("1900-01-01", "2100-01-01")   # read every row of a raw weather file (no filter)


def silver_dir(cfg: dict) -> Path:
    """<data_dir>/silver (created if needed)."""
    path = Path(cfg["data_dir"]) / "silver"
    path.mkdir(parents=True, exist_ok=True)
    return path


def connect(threads: int | None = None) -> duckdb.DuckDBPyConnection:
    """An in-memory DuckDB connection whose session time zone is UTC.

    DuckDB shows and computes TIMESTAMPTZ values in the session time zone, which is the PC's zone
    by default: minute(valid) or a timestamp sent back to pandas would then be local time.
    Golden rule 1: every time in UTC.
    """
    con = duckdb.connect()
    con.execute("SET TimeZone = 'UTC'")
    if threads:
        con.execute(f"SET threads = {int(threads)}")   # worker processes: 1 thread each
    return con


def read_sql(name: str, sql_dir: Path = SQL_DIR) -> str:
    """Text of <sql_dir>/<name>.sql (default folder: sql/silver; Gold passes sql/gold)."""
    return (sql_dir / f"{name}.sql").read_text(encoding="utf-8")


def run_sql(con: duckdb.DuckDBPyConnection, name: str, params: dict | None = None,
            sql_dir: Path = SQL_DIR, **relations: pd.DataFrame) -> pd.DataFrame:
    """Run <sql_dir>/<name>.sql on pandas tables and return the result as a pandas table.

    Each keyword argument becomes a table name inside the SQL (run_sql(con, "x", bts=df) lets
    the SQL write FROM bts). `params` fills $name placeholders (e.g. $horizon_h).
    """
    for table_name, df in relations.items():
        con.register(table_name, df)
    try:
        sql = read_sql(name, sql_dir)
        result = con.execute(sql, params) if params else con.execute(sql)
        return result.df()
    finally:
        for table_name in relations:
            con.unregister(table_name)


def write_parquet(df: pd.DataFrame, path: Path) -> None:
    """Write a Parquet file atomically: a temporary file first, then rename, so a crash never
    leaves half a file that a resumed run would take as finished."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    df.to_parquet(tmp, index=False)
    tmp.replace(path)


def _jsonable(value):
    """Numbers / timestamps of numpy and pandas -> plain JSON values."""
    if hasattr(value, "item"):                 # numpy scalars (int64, float64, bool_)
        return value.item()
    if isinstance(value, pd.Timestamp | pd.Timedelta):
        return str(value)
    if pd.api.types.is_scalar(value) and pd.isna(value):
        return None
    raise TypeError(f"not JSON serialisable: {type(value)}")


def write_log(cfg: dict, table: str, part: str, info: dict) -> Path:
    """Save the log of one build step as silver/_logs/<table>_<part>.json and return its path."""
    path = silver_dir(cfg) / "_logs" / f"{table}_{part}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(info, indent=2, default=_jsonable), encoding="utf-8")
    return path


def months_between(start: str, end: str) -> list[str]:
    """['2025-06', '2025-07', '2025-08'] for start='2025-06', end='2025-08' (both included)."""
    return [p.strftime("%Y-%m") for p in pd.period_range(start, end, freq="M")]


class Timer:
    """with Timer() as t: ... ; t.seconds = time spent inside the block."""

    def __enter__(self):
        self.start = time.perf_counter()
        self.seconds = 0.0
        return self

    def __exit__(self, *exc):
        self.seconds = round(time.perf_counter() - self.start, 2)
        return False


def value_counts(series: pd.Series) -> dict:
    """{value: count} with missing values shown as '<NA>' (for the JSON logs)."""
    return {str(k): int(v) for k, v in series.fillna("<NA>").value_counts().items()}
