"""Tests of the Phase 4 fusion (src/models/fusion.py, src/models/report_phase4.py).

Hand-made inputs only (CI can run them): masks, modality dropout only in training, the next-leg
loss only on labelled rows, every modality subset builds with every architecture, the Arrow
joins, the month-by-month rotation arrays, the architecture rule and the test lock.
"""
import itertools

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
import torch

from src.models import data, fusion, neural, report, report_phase4, rotation
from src.models.fusion import ARCHITECTURES, MODALITIES, FusionSpec
from src.models.tabular import TabularPrep

DEV = torch.device("cpu")
DIMS = {"metar": 8, "taf": 8, "radar": 6}
N_LEG_NUMBERS = len(rotation.LEG_NUMBERS) + len(rotation.LEG_NULLABLE)
SUBSETS = [tuple(c) for k in range(1, 5) for c in itertools.combinations(MODALITIES, k)]
# a config whose data_dir does not exist: a TestSetLocked error proves the lock is checked
# before any file is read
CFG = {"data_dir": "Z:/no/such/folder", "results_dir": "Z:/no/such/results",
       "split": {"train": ["2024-01-01", "2025-12-31"],
                 "validation": ["2026-01-01", "2026-02-28"],
                 "test": ["2026-03-01", "2026-10-27"]}}


def _tables(seed: int = 0) -> neural.Tables:
    rng = np.random.default_rng(seed)
    return neural.Tables({"metar": rng.normal(size=(5, 8)).astype("float32"),
                          "taf": rng.normal(size=(4, 8)).astype("float32"),
                          "radar": rng.normal(size=(3, 6)).astype("float32")}, DEV)


def _arrays(spec: FusionSpec, seed: int = 0) -> neural.Arrays:
    """6 flights. Flight 0: every slot masked and no earlier leg; flight 1: first slot masked,
    the others on rows 1-2; flight 2: every slot on row 0; flights 3-5 random."""
    rng = np.random.default_rng(seed)
    n, slots = 6, spec.slots
    index = rng.integers(1, 3, (n, len(slots)))
    index[0, :] = -1
    if len(slots):
        index[1, 0] = -1
    index[2, :] = 0
    seq_len = np.array([0, 1, 2, 3, 0, 8], dtype=np.int8)
    seq_numbers = np.zeros((n, rotation.MAX_LEGS, N_LEG_NUMBERS), dtype=np.float32)
    seq_codes = np.zeros((n, rotation.MAX_LEGS, 3), dtype=np.int16)
    for i, k in enumerate(seq_len):
        seq_numbers[i, :k] = rng.normal(size=(k, N_LEG_NUMBERS))
        seq_codes[i, :k] = rng.integers(1, 4, (k, 3))
    y = rng.normal(10, 20, n).astype("float32")
    tab = "tabular" in spec.modalities
    rot = "rotation" in spec.modalities
    return neural.Arrays(
        y_delay=y, y_late=(y >= 15).astype("float32"),
        numbers=rng.normal(size=(n, 4)).astype("float32") if tab else None,
        codes=rng.integers(0, 5, (n, 2)).astype(np.int16) if tab else None,
        slot_index=index.astype(np.int32) if len(slots) else None,
        slot_table=[t for _, t, _ in slots],
        seq_numbers=seq_numbers if rot else None, seq_codes=seq_codes if rot else None,
        seq_len=seq_len if rot else None,
        y_next=rng.normal(5, 10, n).astype("float32"),
        next_ok=np.array([1, 0, 1, 0, 0, 1], dtype="float32"))


def _net(arch: str, spec: FusionSpec, **kw) -> fusion.FusionNet:
    sequence = (neural.RotationEncoder(N_LEG_NUMBERS, 4, 6, hidden=8)
                if "rotation" in spec.modalities else None)
    tab = "tabular" in spec.modalities
    settings = {"token_dim": 16, "tabular_hidden": (16,), "hidden": (16,), "dropout": 0.0,
                "heads": 2, "layers": 2, **kw}
    torch.manual_seed(0)
    return fusion.FusionNet(arch, spec, [DIMS[t] for _, t, _ in spec.slots],
                            n_numbers=4 if tab else 0, cardinalities=[5, 5] if tab else (),
                            sequence=sequence, **settings)


def _outputs(net, arrays, tables) -> np.ndarray:
    p = fusion.predict(net, arrays, tables, DEV)
    return np.stack([p["minutes"], p["prob"], p["next"]], axis=1)


# ---- what a model sees --------------------------------------------------------------------------

def test_spec_order_slots_and_names():
    spec = FusionSpec(("radar", "tabular"))
    assert spec.modalities == ("tabular", "radar")
    assert [s for s, _, _ in FusionSpec().slots] == ["o_metar", "o_taf", "d_metar", "d_taf",
                                                    "o_radar", "d_radar"]
    assert [s for s, _, _ in FusionSpec(no_destination=True).slots] == ["o_metar", "o_taf",
                                                                       "o_radar"]
    assert FusionSpec(("tabular", "rotation")).slots == []
    for bad in ((), ("tabular", "tabular"), ("tabular", "weather")):
        with pytest.raises(ValueError):
            FusionSpec(bad)
    assert fusion.default_run_name("late", FusionSpec(), 2026) == "p4_late_s2026_v2"
    assert fusion.default_run_name("late", FusionSpec(), 2026, version=1) == "p4_late_s2026"
    assert fusion.default_run_name("gated", FusionSpec(("text", "tabular"), True), 2027) \
        == "p4_gated_tab+text_no_dest_s2027_v2"


def test_no_destination_removes_every_x_d_input():
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({c: rng.integers(0, 2, 10).astype("float32") for c in data.FEATURES})
    with_dest, _ = fusion.fusion_features(rows, FusionSpec())
    without, _ = fusion.fusion_features(rows, FusionSpec(no_destination=True))
    assert any(c.startswith("x_d_") for c in with_dest)
    assert not any(c.startswith("x_d_") for c in without)
    assert set(with_dest) - set(without) == {c for c in with_dest if c.startswith("x_d_")}
    assert "x_dest" in without          # the destination airport is not weather: it stays


@pytest.mark.parametrize("dropped", [("radar",), ("text",), ("text", "radar")])
def test_drop_source_removes_exactly_its_slots_and_inputs(dropped):
    rng = np.random.default_rng(0)
    rows = pd.DataFrame({c: rng.integers(0, 2, 10).astype("float32") for c in data.FEATURES})
    full, _ = fusion.fusion_features(rows, FusionSpec())
    spec = FusionSpec(drop_sources=dropped)
    kept, _ = fusion.fusion_features(rows, spec)
    removed = set(full) - set(kept)
    prefixes = tuple(p for b in dropped for p in fusion.BLOCK_PREFIXES[b])
    assert removed == {c for c in full if c.startswith(prefixes)} and removed
    assert all(fusion.block_of(c) not in dropped for c in kept)
    assert set(kept) <= set(full)                  # nothing else changes
    # the source's slots go too; the other source keeps its slots
    assert spec.modalities == tuple(m for m in MODALITIES if m not in dropped)
    assert {mo for _, _, mo in spec.slots} == {"text", "radar"} - set(dropped)
    # radar only: slots-only removal keeps the radar numbers, the source removal does not
    slots_only, _ = fusion.fusion_features(rows, FusionSpec(("tabular", "rotation", "text")))
    if dropped == ("radar",):
        assert any(c.startswith("x_o_radar") for c in slots_only)
        assert not any(c.startswith("x_o_radar") for c in kept)


def test_drop_source_names_labels_and_rules():
    name = fusion.default_run_name
    assert name("cross_attention", FusionSpec(drop_sources=("radar",)), 2026) \
        == "p4_cross_attention_drop_radar_s2026_v2"
    # the removed modality may be named or not: same model, same name
    assert FusionSpec(("tabular", "rotation", "text"), drop_sources=("radar",)) \
        == FusionSpec(drop_sources=("radar",))
    assert name("cross_attention", FusionSpec(drop_sources=("radar", "text")), 2027) \
        == "p4_cross_attention_drop_text+radar_s2027_v2"
    assert name("late", FusionSpec(("tabular",), drop_sources=("text",)), 2026) \
        == "p4_late_tab_drop_text_s2026_v2"
    assert FusionSpec(drop_sources=("text", "radar")).label() \
        == "tabular + rotation, weather sources removed"
    with pytest.raises(ValueError, match="tabular"):     # without tabular: only a subset
        FusionSpec(("rotation", "text"), drop_sources=("text",))
    with pytest.raises(ValueError):
        FusionSpec(drop_sources=("rotation",))
    saved = {"modalities": ["tabular", "rotation"], "no_destination": False,
             "drop_sources": ["text", "radar"]}
    assert fusion.spec_of(saved) == FusionSpec(drop_sources=("text", "radar"))
    assert fusion.spec_of({"modalities": list(MODALITIES), "no_destination": True}) \
        == FusionSpec(no_destination=True)          # runs saved before drop_sources existed


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_a_removed_source_is_never_drawn_by_the_modality_dropout(arch):
    rows = _tab_rows()
    spec = FusionSpec(drop_sources=("radar",))
    features = [c for c in TAB_COLUMNS if fusion.block_of(c) != "radar"]
    prep = TabularPrep.fit(rows, features)
    hidden = {b: fusion.hidden_encoding(prep, b) for b in fusion.BLOCKS}
    assert hidden["radar"]["numbers"] == [] and hidden["radar"]["codes"] == []
    net = fusion.FusionNet(arch, spec, [DIMS[t] for _, t, _ in spec.slots],
                           n_numbers=len(prep.numeric_names),
                           cardinalities=prep.cardinalities,
                           sequence=neural.RotationEncoder(N_LEG_NUMBERS, 4, 6, hidden=8),
                           token_dim=16, tabular_hidden=(16,), hidden=(16,), dropout=0.0,
                           heads=2, layers=1, hidden_tabular=hidden)
    assert net.active == [True, False]          # text still drawn, radar has nothing left
    none = FusionSpec(drop_sources=("text", "radar"))
    prep = TabularPrep.fit(rows, [c for c in TAB_COLUMNS if fusion.block_of(c) is None])
    net = fusion.FusionNet(arch, none, [], n_numbers=len(prep.numeric_names),
                           cardinalities=prep.cardinalities,
                           sequence=neural.RotationEncoder(N_LEG_NUMBERS, 4, 6, hidden=8),
                           token_dim=16, tabular_hidden=(16,), hidden=(16,), dropout=0.0,
                           heads=2, layers=1,
                           hidden_tabular={b: fusion.hidden_encoding(prep, b)
                                           for b in fusion.BLOCKS})
    assert net.active == [False, False]


# ---- every subset builds ------------------------------------------------------------------------

@pytest.mark.parametrize("no_destination", [False, True])
@pytest.mark.parametrize("subset", SUBSETS, ids="+".join)
@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_every_modality_subset_builds(arch, subset, no_destination):
    spec = FusionSpec(subset, no_destination)
    net, arrays, tables = _net(arch, spec), _arrays(spec), _tables()
    b = neural.batch(arrays, np.arange(len(arrays)), tables, DEV)
    net.train()
    loss = fusion.fusion_loss(net, b, {"mae": 10.0, "next_mae": 10.0})
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)
    out = _outputs(net, arrays, tables)
    assert out.shape == (len(arrays), 3) and np.isfinite(out).all()


def test_tabular_and_rotation_inputs_must_match_the_spec():
    with pytest.raises(ValueError, match="tabular"):
        fusion.FusionNet("late", FusionSpec(("text",)), [8, 8, 8, 8], n_numbers=4)
    with pytest.raises(ValueError, match="rotation"):
        fusion.FusionNet("late", FusionSpec(("tabular",)), [], n_numbers=4,
                         sequence=neural.RotationEncoder(N_LEG_NUMBERS, 4, 6, hidden=8))
    with pytest.raises(ValueError, match="slot"):
        fusion.FusionNet("late", FusionSpec(("tabular", "radar")), [6], n_numbers=4)


# ---- masks --------------------------------------------------------------------------------------

@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_masked_slots_and_empty_sequences_never_change_the_output(arch):
    spec = FusionSpec()
    net, arrays, tables = _net(arch, spec).eval(), _arrays(spec), _tables()
    before = _outputs(net, arrays, tables)
    for t in tables.tensors.values():          # row 0 = the clamped row of every masked slot
        t[0] = 1000.0
    arrays.seq_numbers[0] = 77.0               # flight 0 has no earlier leg
    arrays.seq_numbers[4] = -55.0              # neither has flight 4
    after = _outputs(net, arrays, tables)
    uses_row0 = (arrays.slot_index == 0).any(axis=1)
    assert np.allclose(before[~uses_row0], after[~uses_row0])
    assert not np.allclose(before[uses_row0], after[uses_row0])


def test_gate_weights_cover_the_present_modalities_only():
    spec = FusionSpec()
    net, arrays, tables = _net("gated", spec).eval(), _arrays(spec), _tables()
    p = fusion.predict(net, arrays, tables, DEV)
    w, here = p["weights"], p["here"]
    assert np.allclose(w.sum(axis=1), 1.0)
    assert (w[here == 0] == 0).all()
    names = net.gate_modalities
    assert here[0, names.index("text")] == 0 and here[0, names.index("rotation")] == 0
    summary = fusion.gate_summary(net, p)
    assert set(summary["mean"]) == set(MODALITIES)


# ---- modality dropout ---------------------------------------------------------------------------

def test_radar_and_text_blocks_are_drawn_independently_in_training_only():
    n = 200_000
    assert torch.equal(fusion.draw_keep(n, [True, True], 0.15, False, DEV), torch.ones(n, 2))
    assert torch.equal(fusion.draw_keep(n, [True, True], 0.0, True, DEV), torch.ones(n, 2))
    torch.manual_seed(0)
    keep = fusion.draw_keep(n, [True, True], 0.15, True, DEV)
    text_hidden, radar_hidden = keep[:, 0] == 0, keep[:, 1] == 0
    assert abs(text_hidden.float().mean().item() - 0.15) < 0.005
    assert abs(radar_hidden.float().mean().item() - 0.15) < 0.005
    both = (text_hidden & radar_hidden).float().mean().item()
    assert abs(both - 0.15 ** 2) < 0.003                       # independent blocks
    assert (fusion.draw_keep(n, [False, True], 0.15, True, DEV)[:, 0] == 1).all()  # no input
    outage = fusion.draw_keep(n, [True, True], 0.15, False, DEV, force_hide={"radar"})
    assert (outage[:, 1] == 0).all() and (outage[:, 0] == 1).all()


# ---- a hidden source looks like a real missing source -------------------------------------------

TAB_COLUMNS = ["x_airline", "x_prev_dep_delay", "x_buffer_min",
               "x_o_radar_share_ge40", "x_o_radar_n_frames", "x_d_radar_share_ge20",
               "x_d_radar_max_dbz_near", "x_d_radar_n_frames",
               "x_d_metar_ok", "x_d_metar_wind_kt", "x_d_metar_gust_kt", "x_o_metar_vis_sm",
               "x_d_taf_covered", "x_d_taf_kind", "x_d_taf_ceiling_min", "x_o_taf_ts"]


def _tab_rows(n: int = 200, seed: int = 0) -> pd.DataFrame:
    """Gold-like rows: sources present, except rows 0-9 (destination radar missing as Gold
    writes it), 10-19 (origin radar missing), 20-29 (destination METAR missing) and 30-49
    (destination TAF missing). The origin METAR / TAF are never missing in Gold."""
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame({
        "x_airline": pd.Categorical(rng.choice(["AA", "DL", "WN"], n)),
        "x_prev_dep_delay": rng.normal(5, 20, n), "x_buffer_min": rng.uniform(25, 200, n),
        "x_o_radar_share_ge40": rng.uniform(0, 5, n), "x_o_radar_n_frames": np.full(n, 3.0),
        "x_d_radar_share_ge20": rng.uniform(0, 30, n),
        "x_d_radar_max_dbz_near": rng.uniform(-35, 60, n), "x_d_radar_n_frames": np.full(n, 3.0),
        "x_d_metar_ok": np.ones(n), "x_d_metar_wind_kt": rng.uniform(0, 30, n),
        "x_d_metar_gust_kt": np.where(rng.random(n) < 0.2, rng.uniform(15, 40, n), np.nan),
        "x_o_metar_vis_sm": rng.uniform(1, 10, n), "x_d_taf_covered": np.ones(n),
        "x_d_taf_kind": pd.Categorical(rng.choice(["routine", "amendment"], n)),
        "x_d_taf_ceiling_min": np.where(rng.random(n) < 0.5, rng.uniform(500, 9000, n),
                                        np.nan),
        "x_o_taf_ts": (rng.random(n) < 0.1).astype(float)})
    radar, o_radar, metar, taf = slice(0, 10), slice(10, 20), slice(20, 30), slice(30, 50)
    rows.loc[radar, ["x_d_radar_share_ge20", "x_d_radar_max_dbz_near"]] = np.nan
    rows.loc[radar, "x_d_radar_n_frames"] = 0.0
    rows.loc[o_radar, "x_o_radar_share_ge40"] = np.nan
    rows.loc[o_radar, "x_o_radar_n_frames"] = 0.0
    rows.loc[metar, ["x_d_metar_wind_kt", "x_d_metar_gust_kt"]] = np.nan
    rows.loc[metar, "x_d_metar_ok"] = 0.0
    rows.loc[taf, ["x_d_taf_ceiling_min"]] = np.nan
    rows.loc[taf, "x_d_taf_kind"] = np.nan
    rows.loc[taf, "x_d_taf_covered"] = 0.0
    return rows


def _encoded(prep, rows):
    return (torch.as_tensor(prep.numbers(rows)), torch.as_tensor(prep.codes(rows)))


def test_missing_value_follows_gold():
    assert fusion.missing_value("x_d_radar_n_frames") == 0.0
    assert fusion.missing_value("x_o_metar_ok") == 0.0 and fusion.missing_value(
        "x_d_taf_covered") == 0.0
    for col in ("x_d_radar_share_ge40", "x_o_metar_gust_kt", "x_d_taf_kind", "x_o_taf_age_h"):
        assert np.isnan(fusion.missing_value(col))
    assert fusion.block_of("x_d_taf_kind") == "text" and fusion.block_of("x_dest") is None
    with pytest.raises(ValueError):
        fusion.missing_value("x_buffer_min")


# the first row of _tab_rows where each source is really missing (as Gold writes it)
REAL_MISSING = {"x_d_radar": 0, "x_o_radar": 10, "x_d_metar": 20, "x_d_taf": 30}


@pytest.mark.parametrize("block", fusion.BLOCKS)
def test_hidden_flight_equals_a_real_flight_with_the_source_missing(block):
    from src.models.tabular import TabularPrep

    rows = _tab_rows()
    prep = TabularPrep.fit(rows, TAB_COLUMNS)
    hidden = {block: fusion.hidden_encoding(prep, block)}
    present = rows.iloc[50:].reset_index(drop=True)          # every source present
    numbers, codes = _encoded(prep, present)
    keep = torch.ones(len(present), 2)
    keep[:, fusion.BLOCKS.index(block)] = 0
    got_numbers, got_codes = fusion.apply_hidden(numbers, codes, keep, hidden)
    # 1. identical to encoding the Gold missing values with the same fitted prep
    want_numbers, want_codes = _encoded(prep, fusion.hide_source(present, block))
    assert torch.allclose(got_numbers, want_numbers) and torch.equal(got_codes, want_codes)
    # 2. identical to real flights whose source is missing: the source's inputs copied from a
    #    real missing row of the same side (the origin METAR / TAF are never missing in Gold:
    #    no real example, they follow the same rule, checked in 1.)
    real, compared = present.copy(), set()
    for col in [c for c in TAB_COLUMNS if fusion.block_of(c) == block]:
        source = next((p for p in REAL_MISSING if col.startswith(p)), None)
        if source is not None:
            real[col] = rows.loc[REAL_MISSING[source], col]
            compared.add(col)
    assert compared
    real_numbers, real_codes = _encoded(prep, real)
    cols = [j for j, name in enumerate(prep.numeric_names) if name.split("__")[0] in compared]
    assert torch.allclose(got_numbers[:, cols], real_numbers[:, cols])
    assert torch.equal(got_codes, real_codes)                 # x_d_taf_kind -> missing code


@pytest.mark.parametrize("block", fusion.BLOCKS)
def test_only_the_inputs_of_the_hidden_source_change(block):
    from src.models.tabular import TabularPrep

    rows = _tab_rows()
    prep = TabularPrep.fit(rows, TAB_COLUMNS)
    numbers, codes = _encoded(prep, rows)
    keep = torch.ones(len(rows), 2)
    keep[::2, fusion.BLOCKS.index(block)] = 0                  # every second flight hidden
    hidden = {b: fusion.hidden_encoding(prep, b) for b in fusion.BLOCKS}
    got_numbers, got_codes = fusion.apply_hidden(numbers, codes, keep, hidden)
    changed = (got_numbers != numbers).any(dim=0)
    names = [prep.numeric_names[j] for j in torch.nonzero(changed).flatten().tolist()]
    assert names and all(fusion.block_of(n.split("__")[0]) == block for n in names)
    assert torch.equal(got_numbers[1::2], numbers[1::2])      # kept flights untouched
    assert torch.equal(numbers, _encoded(prep, rows)[0])      # inputs never changed in place
    code_changed = [prep.categorical[j] for j in
                    torch.nonzero((got_codes != codes).any(dim=0)).flatten().tolist()]
    assert all(fusion.block_of(c) == block for c in code_changed)
    assert ("x_d_taf_kind" in code_changed) == (block == "text")


def _tab_net(arch, prep, **kw):
    spec = FusionSpec()
    sequence = neural.RotationEncoder(N_LEG_NUMBERS, 4, 6, hidden=8)
    settings = {"token_dim": 16, "tabular_hidden": (16,), "hidden": (16,), "dropout": 0.0,
                "heads": 2, "layers": 2, **kw}
    torch.manual_seed(0)
    return fusion.FusionNet(arch, spec, [DIMS[t] for _, t, _ in spec.slots],
                            n_numbers=len(prep.numeric_names),
                            cardinalities=prep.cardinalities, sequence=sequence,
                            hidden_tabular={b: fusion.hidden_encoding(prep, b)
                                            for b in fusion.BLOCKS}, **settings)


def _tab_arrays(prep, rows) -> neural.Arrays:
    arrays = _arrays(FusionSpec())
    n = len(arrays)
    arrays.numbers = prep.numbers(rows.iloc[50:50 + n]).astype("float32")
    arrays.codes = prep.codes(rows.iloc[50:50 + n]).astype(np.int16)
    return arrays


@pytest.mark.parametrize("arch", ARCHITECTURES)
def test_hiding_a_source_hides_its_slots_and_its_tabular_inputs(arch):
    """Training with probability 1 (and outage mode in evaluation) gives exactly the outputs of
    a flight whose sources are really missing: slots masked + Gold missing values encoded."""
    from src.models.tabular import TabularPrep

    rows = _tab_rows()
    prep = TabularPrep.fit(rows, TAB_COLUMNS)
    tables = _tables()
    net = _tab_net(arch, prep, modality_dropout=1.0)
    arrays = _tab_arrays(prep, rows)

    def raw(arrays_):                     # (minutes, logit, next) in the net's current mode
        with torch.no_grad():
            b = neural.batch(arrays_, np.arange(len(arrays_)), tables, DEV)
            return torch.stack(net(b), dim=1).numpy()

    net.eval()
    first, second = _outputs(net, arrays, tables), _outputs(net, arrays, tables)
    assert np.array_equal(first, second)                      # nothing hidden in evaluation
    net.train()
    hidden = raw(arrays)
    missing = _tab_arrays(prep, fusion.hide_source(fusion.hide_source(rows, "radar"), "text"))
    missing.slot_index[:] = -1
    net.eval()
    assert np.allclose(hidden, raw(missing), atol=1e-5)
    # outage check: radar only, in evaluation
    net.force_hide = {"radar"}
    outage = _outputs(net, arrays, tables)
    net.force_hide = set()
    radar_missing = _tab_arrays(prep, fusion.hide_source(rows, "radar"))
    radar_missing.slot_index[:, 4:] = -1
    assert np.allclose(outage, _outputs(net, radar_missing, tables), atol=1e-5)
    assert not np.allclose(outage, first, atol=1e-5)


# ---- the next-leg loss --------------------------------------------------------------------------

def test_next_leg_loss_uses_labelled_rows_only():
    spec = FusionSpec(("tabular",))
    net, arrays = _net("late", spec), _arrays(spec)
    scales = {"mae": 10.0, "next_mae": 10.0}
    b = neural.batch(arrays, np.arange(len(arrays)), None, DEV)
    base = fusion.fusion_loss(net, b, scales).item()
    unlabelled = b["next_ok"] == 0
    changed = {**b, "y_next": torch.where(unlabelled, b["y_next"] + 500, b["y_next"])}
    assert fusion.fusion_loss(net, changed, scales).item() == pytest.approx(base)
    labelled = {**b, "y_next": torch.where(unlabelled, b["y_next"], b["y_next"] + 500)}
    assert fusion.fusion_loss(net, labelled, scales).item() > base + 1
    none = {**b, "next_ok": torch.zeros_like(b["next_ok"])}
    minutes, logit, _ = net(b)
    two_heads = ((minutes - b["y_delay"]).abs().mean() / 10.0
                 + torch.nn.functional.binary_cross_entropy_with_logits(logit, b["y_late"]))
    assert fusion.fusion_loss(net, none, scales).item() == pytest.approx(two_heads.item())


def test_base_arrays_mask_the_next_leg_label():
    rows = pd.DataFrame({"y_dep_delay": [1.0, 20.0, 3.0], "y_dep_del15": [0.0, 1.0, 0.0],
                         "y_next_dep_delay": [np.nan, 7.0, np.nan],
                         "next_label_ok": [False, True, False]})
    arrays = fusion.base_arrays(rows, None)
    assert arrays.y_next.tolist() == [0.0, 7.0, 0.0] and arrays.next_ok.tolist() == [0, 1, 0]
    assert not np.isnan(arrays.y_next).any()
    rows.loc[0, "next_label_ok"] = True                   # labelled but no next-leg delay
    with pytest.raises(ValueError, match="next-leg"):
        fusion.base_arrays(rows, None)


# ---- joins and arrays ---------------------------------------------------------------------------

def test_slot_rows_join_in_arrow():
    units = pa.table({"id_flight_key": ["a", "b", "c"], "o_metar": ["m1", None, "m2"],
                      "o_radar": ["r1", "r1", None]})
    maps = {"metar": (pa.array(["m2", "m1"], pa.large_string()), np.array([5, 7])),
            "radar": (pa.array(["r1"], pa.large_string()), np.array([0]))}
    slots = [("o_metar", "metar", "text"), ("o_radar", "radar", "radar")]
    out = fusion.slot_rows(units, np.array(["c", "a", "b"], dtype=object), slots, maps)
    assert out.dtype == np.int32 and out.tolist() == [[5, -1], [7, 0], [-1, 0]]
    with pytest.raises(ValueError, match="flight_units"):
        fusion.slot_rows(units, np.array(["a", "z"], dtype=object), slots, maps)
    maps["metar"] = (pa.array(["m2"], pa.large_string()), np.array([5]))
    with pytest.raises(ValueError, match="no cached embedding"):
        fusion.slot_rows(units, np.array(["a"], dtype=object), slots, maps)


def test_stream_to_device_equals_the_cache_reader(tmp_path):
    from src.models import embed

    rng = np.random.default_rng(0)
    files = []
    for i, n in enumerate((7, 5)):
        emb = rng.normal(size=(n, 3)).astype(np.float16)
        files.append(tmp_path / f"part_{i}.parquet")
        embed.write_embeddings(files[-1], [f"u{i}_{j}" for j in range(n)], emb, "unit_key")
    keys, tensor = fusion.stream_to_device(files, DEV, batch_size=3)   # batches cross offsets
    ref_keys, ref = embed.read_embeddings(files, "unit_key")
    assert keys.to_pylist() == list(ref_keys)
    assert np.array_equal(tensor.numpy(), ref)


def _legs(keys_and_lengths) -> pd.DataFrame:
    rows = []
    for key, k in keys_and_lengths:
        for pos in range(1, k + 1):
            rows.append({"id_flight_key": key, "seq_pos": pos,
                         "leg_status": rotation.STATUSES[pos % 2], "origin": f"A{pos}",
                         "dest": f"A{pos + 1}", "dep_delay": float(pos),
                         "arr_delay": float(pos) if pos % 2 else np.nan,
                         "known_min_delay": np.nan, "ground_after_min": 30.0 + pos,
                         "sched_duration_min": 90.0, "hours_before_t_pred": 1.0 + pos})
    return pd.DataFrame(rows)


def test_sequences_filled_month_by_month_equal_one_call():
    may, june = _legs([("f1", 2), ("f2", 3)]), _legs([("f3", 1)])
    prep = rotation.SequencePrep.fit(pd.concat([may, june]))
    keys = ["f3", "f0", "f1", "f2"]
    whole = prep.arrays(keys, pd.concat([may, june]))
    parts = prep.empty(len(keys))
    index = pd.Index(np.asarray(keys, dtype=object))
    assert prep.fill(index, may, *parts) == 5 and prep.fill(index, june, *parts) == 1
    for a, b in zip(whole, parts, strict=True):
        assert np.array_equal(a, b)
    assert parts[2].tolist() == [1, 0, 2, 3]
    with pytest.raises(ValueError, match="two calls"):
        prep.fill(index, june, *parts)


# ---- the architecture rule ----------------------------------------------------------------------

def _cmp(high: float) -> dict:
    return {"mae_diff": high - 0.05, "mae_interval": (high - 0.1, high), "auc_diff": 0.0,
            "auc_interval": (0.0, 0.0), "days": 59}


@pytest.mark.parametrize(("highs", "expected"), [
    ({"cross_attention": 0.02, "gated": 0.01}, "late"),
    ({"cross_attention": -0.01, "gated": 0.05}, "cross_attention"),
    ({"cross_attention": -0.01, "gated": -0.02}, "gated"),     # both pass: lowest MAE
])
def test_architecture_rule_applied_by_code(highs, expected):
    comparisons = {a: _cmp(h) for a, h in highs.items()}
    maes = {"late": 15.10, "cross_attention": 15.00, "gated": 14.95}
    chosen, _ = report_phase4.choose_architecture(comparisons, maes)
    assert chosen == expected
    rule = report.decision_rule(topic=report.FUSION_RULE_TOPIC)   # the rule as written
    text = report_phase4.apply_architecture_rule(comparisons, rule, maes)
    assert text.splitlines()[-1].startswith("Rule:")


def test_architecture_rule_text_must_match_the_code():
    with pytest.raises(ValueError, match="gated"):
        report_phase4.check_rule_text("Late fusion is the default; cross-attention replaces it "
                                      "only if the MAE interval on validation is entirely "
                                      "below 0; lowest validation MAE; seed 2026.")


# ---- the rule first, and the test lock ----------------------------------------------------------

def test_fusion_needs_its_rule(tmp_path):
    log = tmp_path / "learning_log.md"
    log.write_text("## 2026-11-29 · Rule for the Phase 3 encoder choice\n- text\n",
                   encoding="utf-8")
    with pytest.raises(report.RuleMissing):
        fusion.train_fusion(CFG, arch="late", rule_path=log)


def test_fusion_never_reads_a_test_month():
    with pytest.raises(data.TestSetLocked):
        fusion.train_fusion(CFG, arch="late", evaluate=("2026-03", "2026-04"))
    with pytest.raises(data.TestSetLocked):
        fusion.train_fusion(CFG, arch="gated", train=("2024-01", "2026-03"),
                            evaluate=("2026-04", "2026-05"))
    with pytest.raises(ValueError, match="validation split only"):
        fusion.train_fusion(CFG, arch="late", train=("2024-01", "2025-05"),
                            evaluate=("2025-06", "2025-08"))
