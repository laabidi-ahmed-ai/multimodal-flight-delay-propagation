"""Tests of the rotation sequences (Phase 3 step 3.4): sql/phase3/rotation_legs.sql on top of
Gold's own sql/gold/legs.sql, the parity with Gold, the test lock, the GRU's arrays and the
GRU slot.

Hand-made inputs only (the Silver-like rows of tests/test_gold.py), except the test marked
@pytest.mark.data at the end (it reads the real files and is skipped without them).
"""
import numpy as np
import pandas as pd
import pytest
import torch
from test_gold import AIRPORTS, CFG, flights_table, leg, run_gold

from src.features.rotation import ARRIVED, IN_THE_AIR, LATE_ON_GROUND, NOT_DUE
from src.models import data, neural, rotation
from src.transform import gold
from src.transform.schemas import validate
from src.transform.silver_io import connect

CODES = AIRPORTS.rename(columns={"airportsdata_code": "code"})[["airport_id", "code"]]
LOCKED_CFG = {"data_dir": "Z:/no/such/folder",
              "split": {"train": ["2024-01-01", "2025-12-31"],
                        "validation": ["2026-01-01", "2026-02-28"],
                        "test": ["2026-03-01", "2026-10-27"]}}


@pytest.fixture
def con():
    return connect()


def utc(text: str) -> pd.Timestamp:
    return pd.Timestamp(text, tz="UTC")


def sequences(con, rows: list[dict], flights_of_interest: list[str], max_legs: int = 8):
    """rotation_legs.sql on hand-made rows; T_pred = scheduled departure - 2 h (as Gold)."""
    flights = flights_table(rows)
    legs = gold.build_legs(con, flights, threshold_h=4)
    me = flights[flights["flight_key"].isin(flights_of_interest)]
    deps = pd.DataFrame({"flight_key": me["flight_key"],
                         "t_pred": me["sched_dep_utc"] - pd.Timedelta(hours=2)})
    return rotation.rotation_legs_month(con, legs, deps, CODES, max_legs)


def chain(n_earlier: int, start: str = "2025-07-15 00:00", **flight_changes) -> list[dict]:
    """One aircraft: n_earlier legs ATL <-> JFK (60 min, 40 min on the ground), then the flight
    (ATL -> MIA if n_earlier is even, else JFK -> ATL ... the flight leaves the last arrival
    airport). Every leg left and arrived on time."""
    rows, t = [], utc(start)
    here = "ATL"
    for i in range(n_earlier):
        there = "JFK" if here == "ATL" else "ATL"
        rows.append({**leg(here, there, f"{t:%Y-%m-%d %H:%M}", 60, number=100 + i),
                     "flight_key": f"leg{i + 1:02d}"})
        here, t = there, t + pd.Timedelta(minutes=100)
    dest = "MIA" if here == "ATL" else "ATL"
    rows.append({**leg(here, dest, f"{t:%Y-%m-%d %H:%M}", 60, number=999, **flight_changes),
                 "flight_key": "flight"})
    return rows


# ---- the sequence: cases ------------------------------------------------------------------------

def test_broken_link_gives_an_empty_sequence(con):
    rows = [{**leg("JFK", "BOS", "2025-07-15 08:00", 120), "tail": "mm", "flight_key": "p_mm"},
            {**leg("ATL", "MIA", "2025-07-15 11:00"), "tail": "mm", "flight_key": "t_mm"},
            {**leg("JFK", "ATL", "2025-07-15 08:00", 120), "tail": "ov", "flight_key": "p_ov"},
            {**leg("ATL", "MIA", "2025-07-15 09:30"), "tail": "ov", "flight_key": "t_ov"},
            {**leg("JFK", "ATL", "2025-07-15 02:00", 60), "tail": "lg", "flight_key": "p_lg"},
            {**leg("ATL", "MIA", "2025-07-15 11:00"), "tail": "lg", "flight_key": "t_lg"}]
    out = sequences(con, rows, ["t_mm", "t_ov", "t_lg"])
    # airport mismatch, overlap (a swap: no buffer anywhere), 8 h on the ground: no earlier leg
    assert out.empty


def test_cap_at_eight_oldest_first_and_ground_times(con):
    rows = chain(10)
    out = sequences(con, rows, ["flight"])
    assert len(out) == 8 and out["n_earlier"].eq(10).all()
    assert out["seq_pos"].tolist() == list(range(1, 9))
    # the two oldest legs are dropped; positions are oldest -> newest
    assert out["leg_flight_key"].tolist() == [f"leg{i:02d}" for i in range(3, 11)]
    assert out["ground_after_min"].eq(40).all()       # 100 min apart - 60 min of flight
    assert out["sched_duration_min"].eq(60).all()
    # newest leg: leaves 100 min before the flight = 20 min after T_pred (2 h before it)
    assert out["hours_before_t_pred"].iloc[-1] == pytest.approx(-20 / 60)
    assert out["leg_status"].iloc[-1] == NOT_DUE


def test_cancelled_earlier_leg_has_not_left(con):
    rows = chain(3)
    rows[1] = {**leg("JFK", "ATL", "2025-07-15 01:40", 60, number=101, cancelled=1),
               "flight_key": "leg02"}
    out = sequences(con, rows, ["flight"]).set_index("leg_flight_key")
    # flight at 05:00, T_pred 03:00: the cancelled 01:40 leg is "late, still on the ground"
    cancelled = out.loc["leg02"]
    assert cancelled["leg_status"] == LATE_ON_GROUND
    assert pd.isna(cancelled["dep_delay"]) and pd.isna(cancelled["arr_delay"])
    assert cancelled["known_min_delay"] == 80                        # 03:00 - 01:40
    assert cancelled["ts_known_min_delay"] == cancelled["t_pred"]
    assert len(out) == 3                                             # the chain goes on


def test_diverted_earlier_leg_never_arrives(con):
    rows = chain(2)
    rows[0] = {**leg("ATL", "JFK", "2025-07-15 00:00", 60, number=100, diverted=1),
               "flight_key": "leg01"}
    out = sequences(con, rows, ["flight"]).set_index("leg_flight_key")
    diverted = out.loc["leg01"]                     # left 00:00, T_pred 01:20: it would have
    assert diverted["leg_status"] == IN_THE_AIR     # landed at 01:00, but a diversion never does
    assert diverted["dep_delay"] == 0 and pd.isna(diverted["arr_delay"])
    assert pd.isna(diverted["ts_arr_delay"])


def test_leg_in_the_air_at_t_pred(con):
    rows = [{**leg("JFK", "ATL", "2025-07-15 10:00", 120, dep_delay=15.0, arr_delay=20.0),
             "flight_key": "prev"},
            {**leg("ATL", "MIA", "2025-07-15 12:40"), "flight_key": "flight"}]
    out = sequences(con, rows, ["flight"]).iloc[0]
    # T_pred 10:40: left 10:15 (known), lands 12:20 (not known yet)
    assert out["leg_status"] == IN_THE_AIR
    assert out["dep_delay"] == 15 and pd.isna(out["arr_delay"])
    assert out["ts_dep_delay"] == utc("2025-07-15 10:15") <= out["t_pred"]
    assert out["ts_status"] == out["ts_dep_delay"]
    assert out["ground_after_min"] == 40


def test_arrived_and_not_due_legs(con):
    rows = [{**leg("ATL", "JFK", "2025-07-15 06:00", 60, dep_delay=5.0, arr_delay=-3.0),
             "flight_key": "first"},
            {**leg("JFK", "ATL", "2025-07-15 07:40", 60), "flight_key": "second"},
            {**leg("ATL", "MIA", "2025-07-15 09:00"), "flight_key": "flight"}]
    out = sequences(con, rows, ["flight"]).set_index("leg_flight_key")
    first, second = out.loc["first"], out.loc["second"]     # T_pred 07:00
    assert first["leg_status"] == ARRIVED and (first["dep_delay"], first["arr_delay"]) == (5, -3)
    assert first["ts_arr_delay"] == utc("2025-07-15 06:57")
    assert second["leg_status"] == NOT_DUE
    assert second[["dep_delay", "arr_delay", "known_min_delay"]].isna().all()
    assert pd.isna(second["ts_status"]) and second["hours_before_t_pred"] < 0


# ---- the same rules as Gold (parity) and the schema ----------------------------------------------

def test_parity_with_gold_on_hand_made_rows(con):
    """The newest earlier leg is Gold's previous leg and the length follows
    x_chain_leg_number, on the Gold cases of tests/test_gold.py (statuses, cancelled,
    diverted, broken links)."""
    from test_gold import LINK_CASES, status_rows

    rows = status_rows() + chain(10, start="2025-07-16 00:00")
    for tail, (prev, this) in LINK_CASES.items():
        rows += [{**prev, "tail": f"L{tail}", "flight_key": f"lp_{tail}"},
                 {**this, "tail": f"L{tail}", "flight_key": f"lt_{tail}"}]
    gold_rows, _ = run_gold(con, rows, "2025-07")
    gold_rows = gold_rows[gold_rows["label_ok"]]
    flights = flights_table(rows)
    legs = gold.build_legs(con, flights, threshold_h=4)
    deps = pd.DataFrame({"flight_key": gold_rows["id_flight_key"],
                         "t_pred": gold_rows["id_t_pred"]})
    seq = rotation.rotation_legs_month(con, legs, deps, CODES)
    parity = rotation.gold_parity(seq, gold_rows)
    assert {k: parity[k] for k in rotation.MISMATCH_KEYS} == dict.fromkeys(
        rotation.MISMATCH_KEYS, 0)
    # ATL and JFK are hubs: the 10th leg (9 earlier legs) and the flight (10) are both capped
    assert parity["flights_capped"] == 2 and parity["flights_with_legs"] > 5
    seq.insert(1, "month", "2025-07")
    validate(rotation.rotation_legs_schema(4), seq, "hand-made rotation legs")


def test_schema_refuses_leaks_and_broken_link_buffers(con):
    seq = sequences(con, chain(3), ["flight"])
    seq.insert(1, "month", "2025-07")
    schema = rotation.rotation_legs_schema(4)
    validate(schema, seq, "ok")
    late = seq.copy()
    late.loc[0, "ts_dep_delay"] = late.loc[0, "t_pred"] + pd.Timedelta(minutes=1)
    with pytest.raises(ValueError, match="after T_pred"):
        validate(schema, late, "a value known after T_pred")
    swap = seq.copy()
    swap.loc[0, "ground_after_min"] = -30.0                 # an overlap = a swap pattern
    with pytest.raises(ValueError, match="ground_after_min"):
        validate(schema, swap, "a broken link's buffer")
    forbidden = seq.copy()
    forbidden.loc[0, "leg_status"] = LATE_ON_GROUND         # late on the ground but a delay
    with pytest.raises(ValueError, match="departure delay given exactly"):
        validate(schema, forbidden, "a departure delay not known yet")


# ---- test lock ----------------------------------------------------------------------------------

def test_build_never_reads_a_test_month():
    with pytest.raises(data.TestSetLocked):
        rotation.build_rotation_legs(LOCKED_CFG, "2026-02", "2026-03", log=lambda _: None)


def test_silver_test_month_is_never_opened(tmp_path):
    cfg = {**LOCKED_CFG, "data_dir": str(tmp_path)}
    folder = tmp_path / "silver" / "flights"
    folder.mkdir(parents=True)
    for month in ("2026_01", "2026_02"):
        flights_table([leg("ATL", "JFK", f"{month.replace('_', '-')}-15 10:00")])[
            rotation.SILVER_COLUMNS].to_parquet(folder / f"flights_{month}.parquet")
    (folder / "flights_2026_03.parquet").write_bytes(b"not a parquet file: never opened")
    flights, skipped = rotation.read_silver_flights(cfg, "2026-02")
    assert skipped == ["2026-03"] and len(flights) == 2
    # Gold's row order: position in [M-1, M, M+1] x 10^8 + the file row
    assert sorted(flights["row_order"]) == [0, 10**8]


# ---- the GRU's arrays and the GRU slot ----------------------------------------------------------

def legs_frame(rows: list[tuple]) -> pd.DataFrame:
    """(flight, seq_pos, status, origin, dest, dep_delay) -> legs with the other numbers set."""
    df = pd.DataFrame(rows, columns=["id_flight_key", "seq_pos", "leg_status", "origin", "dest",
                                     "dep_delay"])
    df["arr_delay"] = np.where(df["leg_status"].eq(ARRIVED), df["dep_delay"], np.nan)
    df["known_min_delay"] = np.nan
    df["ground_after_min"] = 45.0
    df["sched_duration_min"] = 90.0
    df["hours_before_t_pred"] = 3.0
    return df


def test_sequence_prep_train_only_unseen_and_null():
    train = legs_frame([("a", 1, ARRIVED, "ATL", "JFK", 10.0), ("a", 2, IN_THE_AIR, "JFK", "ATL",
                                                                30.0),
                        ("b", 1, NOT_DUE, "ATL", "MIA", np.nan)])
    prep = rotation.SequencePrep.fit(train)
    assert prep.airports == ["ATL", "JFK", "MIA"] and prep.mean["dep_delay"] == 20.0
    valid = legs_frame([("v", 1, ARRIVED, "XYZ", "ATL", 500.0)])
    numbers, codes, lengths = prep.arrays(["v", "nolegs"], valid)
    assert prep.mean["dep_delay"] == 20.0                     # validation never refits
    assert lengths.tolist() == [1, 0]
    assert codes[0, 0, 1] == rotation.UNSEEN                  # XYZ never seen in training
    assert codes[0, 0, 2] == 1 + prep.airports.index("ATL")
    j = rotation.LEG_NUMBERS.index("dep_delay")
    assert numbers[0, 0, j] == pytest.approx((30.0 - 20.0) / 10.0)   # clipped to training max
    assert not numbers[1].any() and not codes[1].any()        # no earlier leg: all zeros
    n_train, c_train, l_train = prep.arrays(["a", "b"], train)
    k = len(rotation.LEG_NUMBERS) + rotation.LEG_NULLABLE.index("dep_delay")
    assert l_train.tolist() == [2, 1]
    assert n_train[1, 0, j] == 0 and n_train[1, 0, k] == 0    # NULL -> 0 + flag 0
    assert n_train[0, 1, k] == 1                              # given -> flag 1
    assert c_train[0, 0, 0] == 1 + prep.statuses.index(ARRIVED)   # oldest first


def test_gru_slot_masks_empty_sequences_and_ignores_padding():
    torch.manual_seed(0)
    encoder = neural.RotationEncoder(n_numbers=3, n_statuses=4, n_airports=5, hidden=8)
    numbers = torch.randn(3, 4, 3)
    codes = torch.randint(1, 4, (3, 4, 3))
    lengths = torch.tensor([2, 0, 4])
    out, present = encoder({"seq_numbers": numbers, "seq_codes": codes, "seq_len": lengths})
    assert present.tolist() == [1.0, 0.0, 1.0] and not out[1].any()
    changed = numbers.clone()
    changed[0, 2:] = 99.0                                     # padding after the 2nd leg
    changed[1] = -5.0                                         # an empty sequence's padding
    out2, _ = encoder({"seq_numbers": changed, "seq_codes": codes, "seq_len": lengths})
    assert torch.allclose(out, out2)


def test_rotation_network_trains_and_returns_embeddings():
    rng = np.random.default_rng(0)
    n, legs = 300, 8
    lengths = rng.integers(0, legs + 1, n).astype(np.int8)
    arrays = neural.Arrays(
        y_delay=rng.normal(0, 20, n).astype(np.float32),
        y_late=(rng.random(n) < 0.2).astype(np.float32),
        seq_numbers=rng.normal(size=(n, legs, 9)).astype(np.float32),
        seq_codes=rng.integers(0, 4, (n, legs, 3)).astype(np.int16), seq_len=lengths)
    net = neural.UnimodalNet(sequence=neural.RotationEncoder(9, 4, 4, hidden=16), median=0.0,
                             late_rate=0.2)
    fitted = neural.fit(net, arrays, arrays, None, torch.device("cpu"), mae_scale=16.0,
                        batch_size=64, max_epochs=2, log=lambda _: None)
    minutes, prob, emb = neural.predict(fitted.net, arrays, None, torch.device("cpu"),
                                        embeddings=True)
    assert emb.shape == (n, neural.EMB_DIM) and np.isfinite(minutes).all()
    assert ((prob > 0) & (prob < 1)).all()


def test_rotation_reference_inputs_are_rotation_columns_only():
    from src.models.train_unimodal import number_columns

    cols = number_columns("rotation_numbers", list(data.FEATURES))
    assert set(cols) == {"x_has_prev", "x_buffer_min", "x_prev_status", "x_prev_dep_delay",
                         "x_prev_arr_delay", "x_prev_known_min_delay", "x_chain_leg_number",
                         "x_chain_hours", "x_chain_max_known_delay"}
    assert not [c for c in cols if "break_reason" in c or c.startswith("aux_")]
    assert CFG["chain_break_ground_time_hours"] == 4


# ---- the real file (skipped without it) ---------------------------------------------------------

@pytest.mark.data
def test_rotation_legs_file_matches_gold():
    """On every training and validation month: the sequences agree with Gold (newest earlier
    leg = Gold's previous leg: key, status, delays, buffer; length = min(x_chain_leg_number -
    1, 8)), no value is known after T_pred, no test month, and the schema holds."""
    from src.ingest.utils import load_config

    cfg = load_config()
    if not rotation.legs_file(cfg).exists():
        pytest.skip("no rotation_legs.parquet under phase3_dir")
    months = data.split_months(cfg, "train") + data.split_months(cfg, "validation")
    schema = rotation.rotation_legs_schema(data.gold_chain_hours(cfg))
    file_months = set(pd.read_parquet(rotation.legs_file(cfg), columns=["month"])["month"])
    assert file_months <= set(months)                         # never a test month
    for month in months:
        seq = rotation.read_legs(cfg, [month])
        rows = data.read_label_ok(cfg, month, month, rotation.GOLD_COLUMNS)
        parity = rotation.gold_parity(seq, rows)
        assert {k: parity[k] for k in rotation.MISMATCH_KEYS} == dict.fromkeys(
            rotation.MISMATCH_KEYS, 0), month
        assert seq["id_flight_key"].isin(rows["id_flight_key"]).all(), month
        validate(schema, seq, f"rotation legs {month}")
