"""Phase 3 step 3.4: the aircraft rotation as a SEQUENCE (input of the rotation GRU).

For every label_ok flight: the aircraft's earlier legs in its CURRENT chain, at most the last
MAX_LEGS, oldest first, each described only by what is known at the flight's T_pred
(sql/phase3/rotation_legs.sql). Gold is NOT rebuilt:
- the chains come from sql/gold/legs.sql itself (gold.build_legs: the same schedule rules,
  link_rules_at_t_pred, and the threshold the real Gold was built with), run on the Silver
  flights of M-1, M and M+1 with Gold's row order, exactly as build_gold does;
- a chain never crosses a broken link, so a flight with x_has_prev = False has an empty
  sequence, and no break reason or scheduled buffer of a broken link appears anywhere
  (aircraft-swap rule, docs/project_plan.md section 23);
- per leg: status at T_pred, departure delay if it left by T_pred, arrival delay if it arrived
  by T_pred, known minimum delay, scheduled ground time before the next leg of the chain,
  scheduled duration, hours between its scheduled departure and T_pred, origin and
  destination (same rules as previous_leg_status_at_t_pred / known_delay_at). Each known value
  keeps the moment it became known (ts_*), checked <= T_pred.
Test lock: the flights come from data.read_label_ok (a test month raises TestSetLocked) and
the Silver files of test months are never opened (the month after the last validation month
only holds LATER legs). Only the test-month inputs of Phase 4 part 3
(src/models/test_inputs.py, their own folder) pass allow_test. Every month is checked against
Gold (gold_parity): the newest earlier leg is Gold's previous leg (same key, status, delays,
buffer) and the sequence length is min(x_chain_leg_number - 1, MAX_LEGS); a mismatch stops the
build.

Writes <phase3_dir>/units/rotation_legs.parquet (one row per flight and earlier leg, one row
group per month, column `month` for filtered reads) and rotation_legs_log.json. Nothing here
looks at a label.

SequencePrep turns the legs into the GRU's arrays (fitted on TRAINING flights only): numbers
clipped to their training 0.1-99.9 % range and standardised, NULL -> 0 + a 0/1 "known" flag;
status and airports -> integer codes with a training-only vocabulary (0 = padding / unseen).

Command: python -m src.models.rotation [--start YYYY-MM --end YYYY-MM]
"""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pyarrow as pyarrow
import pyarrow.parquet as pq

from src.features.rotation import (
    ARRIVED,
    IN_THE_AIR,
    LATE_ON_GROUND,
    MIN_GROUND_MIN,
    NO_DELAY_DATA,
    NOT_DUE,
)
from src.models import data, units
from src.transform import gold
from src.transform.build_gold import ROW_ORDER_STEP, neighbour_months
from src.transform.schemas import integer, number, one_of, text, utc, validate
from src.transform.silver_io import Timer, connect, months_between, run_sql, silver_dir

MAX_LEGS = 8
STATUSES = (ARRIVED, IN_THE_AIR, LATE_ON_GROUND, NOT_DUE, NO_DELAY_DATA)
# per leg: numbers of the GRU (NULL in the first three = not known at T_pred)
LEG_NUMBERS = ("dep_delay", "arr_delay", "known_min_delay", "ground_after_min",
               "sched_duration_min", "hours_before_t_pred")
LEG_NULLABLE = ("dep_delay", "arr_delay", "known_min_delay")
TS_OF = {"ts_dep_delay": "dep_delay", "ts_arr_delay": "arr_delay",
         "ts_known_min_delay": "known_min_delay"}
TS_COLUMNS = ("ts_status", *TS_OF)
# Silver columns read by sql/gold/legs.sql
SILVER_COLUMNS = ["flight_key", "tail", "OriginAirportID", "DestAirportID", "sched_dep_utc",
                  "sched_arr_utc", "Cancelled", "Diverted", "y_DepDelay", "y_DepDel15",
                  "aux_ArrDelay", "split", "src_row"]
# Gold columns of each flight: T_pred + what the parity check compares (never model inputs here)
GOLD_COLUMNS = ["id_flight_key", "id_split", "id_t_pred", "id_prev_flight_key", "x_has_prev",
                "x_prev_status", "x_prev_dep_delay", "x_prev_arr_delay",
                "x_prev_known_min_delay", "x_buffer_min", "x_chain_leg_number",
                "x_chain_max_known_delay"]
TOLERANCE = 1e-3         # minutes: Gold numbers are read as float32


def legs_file(cfg: dict) -> Path:
    return units.units_dir(cfg) / "rotation_legs.parquet"


def log_file(cfg: dict) -> Path:
    return units.units_dir(cfg) / "rotation_legs_log.json"


def parts_dir(cfg: dict) -> Path:
    return units.units_dir(cfg) / "rotation_legs_parts"


# ---- reading (test lock) ------------------------------------------------------------------------

def read_silver_flights(cfg: dict, month: str, allow_test: bool = False
                        ) -> tuple[pd.DataFrame, list[str]]:
    """Silver flights of M-1, M and M+1 with Gold's row order (build_gold.read_flights: position
    in the 3-month list x ROW_ORDER_STEP + file row), the TEST months never opened (the test
    lock) unless allow_test (test-month inputs of Phase 4 part 3: then every neighbour is read,
    exactly as build_gold did). Returns (flights, the months skipped because they are test
    months)."""
    test = set() if allow_test else set(data.split_months(cfg, "test"))
    parts, skipped = [], []
    for i, m in enumerate(neighbour_months(month)):
        if m in test:
            skipped.append(m)
            continue
        path = silver_dir(cfg) / "flights" / f"flights_{m.replace('-', '_')}.parquet"
        if path.exists():
            df = pd.read_parquet(path, columns=SILVER_COLUMNS)
            df["row_order"] = i * ROW_ORDER_STEP + df["src_row"]
            parts.append(df)
    if not parts:
        raise FileNotFoundError(f"no Silver flights for {month} and its neighbours")
    return pd.concat(parts, ignore_index=True), skipped


# ---- one month (pure: tables in, table out) -----------------------------------------------------

def rotation_legs_month(con, legs: pd.DataFrame, deps: pd.DataFrame, airports: pd.DataFrame,
                        max_legs: int = MAX_LEGS) -> pd.DataFrame:
    """sql/phase3/rotation_legs.sql: legs = gold.build_legs output, deps = (flight_key, t_pred),
    airports = (airport_id, code)."""
    out = run_sql(con, "rotation_legs", {"max_legs": max_legs}, sql_dir=units.SQL_DIR,
                  legs=legs, deps=deps, airports=airports)
    for col in ("t_pred", *TS_COLUMNS):
        out[col] = pd.to_datetime(out[col], utc=True)
    for col in ("n_earlier", "seq_pos"):
        out[col] = out[col].astype("int64")
    for col in LEG_NUMBERS:
        out[col] = out[col].astype("float64")
    return out


def known_delay(seq: pd.DataFrame) -> pd.Series:
    """The largest delay of each leg known at T_pred (chain.sql / known_delay_at): arrived ->
    max(departure, arrival delay), in the air -> departure delay, late on the ground -> the
    known minimum delay, otherwise NaN (nothing known)."""
    status = seq["leg_status"].astype(str)
    arrived = np.fmax(seq["dep_delay"], seq["arr_delay"])
    out = np.where(status.eq(ARRIVED), arrived,
                   np.where(status.eq(IN_THE_AIR), seq["dep_delay"], seq["known_min_delay"]))
    return pd.Series(out, index=seq.index, dtype="float64")


def _differ(a: pd.Series, b: pd.Series) -> int:
    """Rows where two number columns differ (both NaN = equal)."""
    a, b = a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")
    both_nan = np.isnan(a) & np.isnan(b)
    return int((~both_nan & ~(np.abs(a - b) <= TOLERANCE)).sum())


def gold_parity(seq: pd.DataFrame, gold_rows: pd.DataFrame, max_legs: int = MAX_LEGS) -> dict:
    """Mismatches between the sequences and Gold (0 everywhere = same rules as Gold):
    - length = min(x_chain_leg_number - 1, max_legs) for every flight;
    - no earlier leg when x_has_prev is False;
    - on every flight with x_has_prev, the newest earlier leg is Gold's previous leg: same key
      (id_prev_flight_key), status (x_prev_status), departure delay, arrival delay, known
      minimum delay (x_prev_*) and ground time before the flight (x_buffer_min);
    - on flights with at most max_legs earlier legs, the largest known delay of the sequence =
      x_chain_max_known_delay;
    - no value known after T_pred."""
    g = gold_rows.set_index("id_flight_key")
    count = seq.groupby("id_flight_key").size().reindex(g.index, fill_value=0)
    expected = np.minimum(g["x_chain_leg_number"].fillna(1).astype("int64") - 1, max_legs)
    has_prev = g["x_has_prev"].fillna(0).astype(bool)
    newest = seq[seq["seq_pos"].eq(seq["n_earlier"].clip(upper=max_legs))]
    newest = newest.set_index("id_flight_key").reindex(g.index[has_prev])
    prev = g[has_prev]
    n_all = seq.groupby("id_flight_key")["n_earlier"].first().reindex(g.index, fill_value=0)
    short = g.index[n_all.le(max_legs) & n_all.gt(0)]
    seq_max = known_delay(seq).groupby(seq["id_flight_key"]).max().reindex(short)
    late_ts = sum(int((seq[c] > seq["t_pred"]).sum()) for c in TS_COLUMNS)
    return {
        "flights": int(len(g)), "flights_with_legs": int((count > 0).sum()),
        "legs": int(len(seq)), "flights_capped": int((n_all > max_legs).sum()),
        "length_mismatch": int((count.to_numpy() != expected.to_numpy()).sum()),
        "legs_without_prev": int(((count > 0) & ~has_prev).sum()),
        "prev_key_mismatch": int((newest["leg_flight_key"].astype(object).to_numpy()
                                  != prev["id_prev_flight_key"].astype(object).to_numpy()).sum()),
        "prev_status_mismatch": int((newest["leg_status"].astype(object).to_numpy()
                                     != prev["x_prev_status"].astype(object).to_numpy()).sum()),
        "prev_dep_delay_mismatch": _differ(newest["dep_delay"], prev["x_prev_dep_delay"]),
        "prev_arr_delay_mismatch": _differ(newest["arr_delay"], prev["x_prev_arr_delay"]),
        "prev_known_min_delay_mismatch": _differ(newest["known_min_delay"],
                                                 prev["x_prev_known_min_delay"]),
        "buffer_mismatch": _differ(newest["ground_after_min"], prev["x_buffer_min"]),
        "chain_max_known_delay_mismatch": _differ(seq_max,
                                                  g.loc[short, "x_chain_max_known_delay"]),
        "values_known_after_t_pred": late_ts,
    }


MISMATCH_KEYS = ("length_mismatch", "legs_without_prev", "prev_key_mismatch",
                 "prev_status_mismatch", "prev_dep_delay_mismatch", "prev_arr_delay_mismatch",
                 "prev_known_min_delay_mismatch", "buffer_mismatch",
                 "chain_max_known_delay_mismatch", "values_known_after_t_pred")


# ---- schema -------------------------------------------------------------------------------------

def _one_per_position(df: pd.DataFrame) -> bool:
    """Per flight, the positions are 1..k exactly once (k = its number of rows)."""
    g = df.groupby("id_flight_key")["seq_pos"]
    return bool((g.max() == g.size()).all() and not df.duplicated(["id_flight_key",
                                                                  "seq_pos"]).any())


def rotation_legs_schema(chain_hours: float, max_legs: int = MAX_LEGS,
                         min_ground_min: float = MIN_GROUND_MIN) -> pa.DataFrameSchema:
    """Strict checks of rotation_legs: types, ranges, the values allowed for each status, every
    ts_ <= T_pred, positions 1..k per flight, ground times of valid links only."""
    status = lambda df: df["leg_status"].astype(str)          # noqa: E731
    return pa.DataFrameSchema(
        {"id_flight_key": text(), "month": text(), "t_pred": utc(),
         "n_earlier": integer(1), "seq_pos": integer(1, max_legs), "leg_flight_key": text(),
         "leg_status": one_of(list(STATUSES)),
         "dep_delay": number(), "arr_delay": number(), "known_min_delay": number(0),
         # a link inside a chain is valid: 20 min <= ground time <= threshold
         "ground_after_min": number(min_ground_min, chain_hours * 60, nullable=False),
         "sched_duration_min": number(1, nullable=False),
         "hours_before_t_pred": number(nullable=False),
         "origin": text(), "dest": text(),
         **{c: utc(nullable=True) for c in TS_COLUMNS}},
        checks=[
            pa.Check(lambda df: df["seq_pos"] <= df["n_earlier"].clip(upper=max_legs),
                     error="seq_pos beyond the kept legs"),
            pa.Check(_one_per_position, element_wise=False, error="positions not 1..k"),
            pa.Check(lambda df: df["dep_delay"].notna() == status(df).isin([ARRIVED, IN_THE_AIR]),
                     error="departure delay given exactly when the leg has left"),
            pa.Check(lambda df: df["arr_delay"].notna() == status(df).eq(ARRIVED),
                     error="arrival delay given exactly when the leg has arrived"),
            pa.Check(lambda df: df["known_min_delay"].notna() == status(df).eq(LATE_ON_GROUND),
                     error="known minimum delay given exactly when late on the ground"),
            pa.Check(lambda df: ~status(df).eq(NOT_DUE) | (df["hours_before_t_pred"] < 0),
                     error="a leg not due yet is scheduled after T_pred"),
            pa.Check(lambda df: ~status(df).eq(LATE_ON_GROUND) | (df["hours_before_t_pred"] >= 0),
                     error="a leg late on the ground was due before T_pred"),
            *[pa.Check(lambda df, ts=ts, col=col: df[ts].notna() == df[col].notna(),
                       error=f"{ts} given exactly when {col} is") for ts, col in TS_OF.items()],
            *[pa.Check(lambda df, ts=ts: df[ts].isna() | (df[ts] <= df["t_pred"]),
                       error=f"{ts} after T_pred (leakage)") for ts in TS_COLUMNS],
        ],
        strict=True, coerce=False)


# ---- the build ----------------------------------------------------------------------------------

def airport_codes(cfg: dict) -> pd.DataFrame:
    """(airport_id, code): one code per BTS AirportID, airportsdata_code as Gold's x_origin."""
    airports = pd.read_parquet(silver_dir(cfg) / "airports.parquet",
                               columns=["airport_id", "airportsdata_code", "code_latest"])
    code = airports["airportsdata_code"].fillna(airports["code_latest"])
    return pd.DataFrame({"airport_id": airports["airport_id"], "code": code.astype(str)})


def build_month(con, cfg: dict, month: str, airports: pd.DataFrame, chain_hours: float,
                max_legs: int = MAX_LEGS, allow_test: bool = False) -> tuple[pd.DataFrame, dict]:
    """The sequences of the label_ok flights of one month + its log (counts, parity, time)."""
    with Timer() as t:
        rows = data.read_label_ok(cfg, month, month, GOLD_COLUMNS,       # test lock
                                  allow_test=allow_test)
        flights, skipped = read_silver_flights(cfg, month, allow_test)
        legs = gold.build_legs(con, flights, chain_hours)                   # Gold's legs.sql
        deps = pd.DataFrame({"flight_key": rows["id_flight_key"].astype(str),
                             "t_pred": rows["id_t_pred"]})
        placed = int(deps["flight_key"].isin(legs["flight_key"]).sum())
        seq = rotation_legs_month(con, legs, deps, airports, max_legs)
        seq.insert(1, "month", month)
        parity = gold_parity(seq, rows, max_legs)
    log = {"month": month, "silver_months_skipped_test": skipped,
           "silver_flights_read": int(len(flights)), "label_ok_flights": int(len(rows)),
           "flights_found_in_legs": placed, "match_rate": placed / max(len(rows), 1),
           **parity, "seconds": round(t.seconds, 1)}
    return seq, log


def build_rotation_legs(cfg: dict, start: str, end: str, log=print,
                        allow_test: bool = False) -> dict:
    """Build (resumably: one part per month) and check the sequences of every label_ok flight
    of the Gold months start..end, then write rotation_legs.parquet + its log. allow_test: only
    the test-month inputs of Phase 4 part 3 (their own folder) lift the test lock."""
    months = months_between(start, end)
    data.check_not_test(cfg, months, allow_test)         # before anything is read or created
    chain_hours = data.gold_chain_hours(cfg)
    if chain_hours != cfg["chain_break_ground_time_hours"]:
        raise ValueError(f"the real Gold was built with {chain_hours} h, config says "
                         f"{cfg['chain_break_ground_time_hours']} h")
    airports = airport_codes(cfg)
    schema = rotation_legs_schema(chain_hours)
    con = connect()
    parts = parts_dir(cfg)
    parts.mkdir(parents=True, exist_ok=True)
    logs = []
    with Timer() as total:
        for month in months:
            part = parts / f"rotation_legs_{month.replace('-', '_')}.parquet"
            part_log = part.with_suffix(".json")
            if part.exists() and part_log.exists():
                logs.append(json.loads(part_log.read_text(encoding="utf-8")))
                continue
            seq, month_log = build_month(con, cfg, month, airports, chain_hours,
                                         allow_test=allow_test)
            bad = {k: month_log[k] for k in MISMATCH_KEYS if month_log[k]}
            if bad or month_log["flights_found_in_legs"] != month_log["label_ok_flights"]:
                raise ValueError(f"{month}: the sequences disagree with Gold: {bad}, "
                                 f"{month_log['flights_found_in_legs']:,} of "
                                 f"{month_log['label_ok_flights']:,} flights found in the legs")
            validate(schema, seq, f"rotation legs {month}")
            seq.to_parquet(part.with_suffix(".parquet.part"), index=False)
            part.with_suffix(".parquet.part").replace(part)
            part_log.write_text(json.dumps(month_log, indent=2), encoding="utf-8")
            logs.append(month_log)
            log(f"{month}: {month_log['label_ok_flights']:,} flights, "
                f"{month_log['flights_with_legs']:,} with earlier legs, {month_log['legs']:,} "
                f"legs, parity 0 mismatches ({month_log['seconds']:.0f} s)")
        out = legs_file(cfg)
        tmp = out.with_suffix(".parquet.part")
        writer = None
        for month in months:                             # one row group per month, in order
            table = pq.read_table(parts / f"rotation_legs_{month.replace('-', '_')}.parquet")
            if writer is None:
                writer = pq.ParquetWriter(tmp, table.schema, compression="zstd")
            writer.write_table(table.cast(writer.schema), row_group_size=len(table) + 1)
        writer.close()
        tmp.replace(out)
    totals = {k: int(sum(m[k] for m in logs)) for k in
              ("label_ok_flights", "flights_with_legs", "legs", "flights_capped",
               *MISMATCH_KEYS)}
    info = {"months": [start, end], "max_legs": MAX_LEGS, "chain_hours": chain_hours,
            "totals": totals, "per_month": logs, "seconds": round(total.seconds, 1),
            "file": str(out), "bytes": out.stat().st_size}
    log_file(cfg).write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"rotation legs: {totals['legs']:,} legs of {totals['flights_with_legs']:,} flights "
        f"({totals['label_ok_flights']:,} label_ok), {total.seconds:.0f} s -> {out}")
    return info


def read_legs(cfg: dict, months: list[str], columns=None, dictionary=(),
              allow_test: bool = False) -> pd.DataFrame:
    """The rows of rotation_legs.parquet of some months (test months refused unless allow_test).
    Text columns named in `dictionary` come back as categories (much less memory than one string
    per row)."""
    data.check_not_test(cfg, months, allow_test)
    built = json.loads(log_file(cfg).read_text(encoding="utf-8"))
    on_disk = set(months_between(*built["months"]))
    if not set(months) <= on_disk:
        raise ValueError(f"rotation_legs.parquet has {built['months']}, months asked: "
                         f"{sorted(set(months) - on_disk)}: run python -m src.models.rotation")
    table = pq.read_table(legs_file(cfg), columns=columns, filters=[("month", "in", months)],
                          read_dictionary=list(dictionary) or None)
    return table.to_pandas()


# ---- the GRU's arrays (fitted on training flights only) -----------------------------------------

UNSEEN = 0              # code of padding and of a level never seen in training: a zero vector


@dataclass
class SequencePrep:
    """The fitted preprocessing of the sequences (everything learned from TRAINING flights)."""
    max_legs: int = MAX_LEGS
    clip: dict[str, list[float]] = field(default_factory=dict)
    mean: dict[str, float] = field(default_factory=dict)
    std: dict[str, float] = field(default_factory=dict)
    statuses: list[str] = field(default_factory=list)
    airports: list[str] = field(default_factory=list)

    @classmethod
    def fit(cls, train_legs: pd.DataFrame, max_legs: int = MAX_LEGS) -> SequencePrep:
        """Clip ranges and scales of the leg numbers (given values only) and the vocabularies
        of status and airports (origin and destination share one table), from the legs of
        TRAINING flights."""
        prep = cls(max_legs=max_legs)
        for col in LEG_NUMBERS:
            given = train_legs[col].dropna().to_numpy(dtype="float64")
            low, high = np.quantile(given, (0.001, 0.999)) if len(given) else (0.0, 0.0)
            clipped = np.clip(given, low, high)
            prep.clip[col] = [float(low), float(high)]
            prep.mean[col] = float(clipped.mean()) if len(clipped) else 0.0
            std = float(clipped.std()) if len(clipped) else 0.0
            prep.std[col] = std if std > 0 else 1.0
        prep.statuses = sorted(train_legs["leg_status"].astype(str).unique())
        prep.airports = sorted(set(train_legs["origin"].dropna().astype(str))
                               | set(train_legs["dest"].dropna().astype(str)))
        return prep

    @property
    def numeric_names(self) -> list[str]:
        return [*LEG_NUMBERS, *[f"{c}__known" for c in LEG_NULLABLE]]

    @property
    def n_statuses(self) -> int:
        return 1 + len(self.statuses)

    @property
    def n_airports(self) -> int:
        return 1 + len(self.airports)

    def _codes(self, values: pd.Series, levels: list[str]) -> np.ndarray:
        position = pd.Index(levels).get_indexer(values.astype("object").where(values.notna(),
                                                                              None))
        return np.where(position < 0, UNSEEN, position + 1).astype(np.int16)

    def arrays(self, flight_keys, legs: pd.DataFrame
               ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(numbers (n, max_legs, F) float32, codes (n, max_legs, 3) int16 [status, origin,
        destination], lengths (n,) int8) for the flights `flight_keys`, in their order. Legs of
        other flights are ignored; a flight without legs has length 0 (a masked slot)."""
        keys = pd.Index(np.asarray(flight_keys, dtype=object))
        if not keys.is_unique:
            raise ValueError("flight keys must be unique")
        out = self.empty(len(keys))
        self.fill(keys, legs, *out)
        return out

    def empty(self, n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Arrays of n flights without any leg (filled later by fill)."""
        return (np.zeros((n, self.max_legs, len(self.numeric_names)), dtype=np.float32),
                np.zeros((n, self.max_legs, 3), dtype=np.int16), np.zeros(n, dtype=np.int8))

    def fill(self, keys: pd.Index, legs: pd.DataFrame, numbers: np.ndarray, codes: np.ndarray,
             lengths: np.ndarray) -> int:
        """Write the legs of some flights into arrays made by empty(len(keys)); row = position of
        the flight in `keys`. Can be called once per month to keep memory low, but all the legs
        of one flight must come in the same call. Returns the number of legs written."""
        row = keys.get_indexer(legs["id_flight_key"].astype(object))
        mine = row >= 0
        legs, row = legs[mine], row[mine]
        pos = legs["seq_pos"].to_numpy(dtype=np.int64) - 1
        if (pos < 0).any() or (pos >= self.max_legs).any():
            raise ValueError("seq_pos outside 1..max_legs")
        n = len(keys)
        for j, col in enumerate(LEG_NUMBERS):
            values = legs[col].to_numpy(dtype="float64")
            low, high = self.clip[col]
            scaled = (np.clip(values, low, high) - self.mean[col]) / self.std[col]
            numbers[row, pos, j] = np.where(np.isnan(values), 0.0, scaled)      # NULL -> 0
        for j, col in enumerate(LEG_NULLABLE, start=len(LEG_NUMBERS)):
            numbers[row, pos, j] = legs[col].notna().to_numpy(dtype=np.float32)  # + a flag
        codes[row, pos, 0] = self._codes(legs["leg_status"], self.statuses)
        codes[row, pos, 1] = self._codes(legs["origin"], self.airports)
        codes[row, pos, 2] = self._codes(legs["dest"], self.airports)
        count = np.bincount(row, minlength=n)
        if (count > self.max_legs).any():
            raise ValueError("more legs than max_legs for a flight")
        if ((count > 0) & (lengths > 0)).any():
            raise ValueError("the legs of a flight came in two calls")
        last = np.zeros(n, dtype=np.int64)
        np.maximum.at(last, row, pos + 1)
        if (last != count).any():
            raise ValueError("positions are not 1..k for every flight")
        lengths += count.astype(np.int8)
        return int(len(row))

    def to_dict(self) -> dict:
        return asdict(self)


# ---- command line -------------------------------------------------------------------------------

def main(argv=None) -> None:
    """python -m src.models.rotation [--start YYYY-MM --end YYYY-MM]
    Default: the training and validation months (config split); the test months are locked."""
    import argparse

    from src.ingest.utils import load_config

    cfg = load_config()
    months = data.split_months(cfg, "train") + data.split_months(cfg, "validation")
    p = argparse.ArgumentParser(description="Build the rotation sequences (Phase 3 step 3.4).")
    p.add_argument("--start", default=months[0])
    p.add_argument("--end", default=months[-1])
    args = p.parse_args(argv)
    build_rotation_legs(cfg, args.start, args.end,
                        log=lambda t: print(f"[{pd.Timestamp.now():%H:%M:%S}] {t}", flush=True))


if __name__ == "__main__":
    main()
