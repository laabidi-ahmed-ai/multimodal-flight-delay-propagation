"""Phase 4 fusion: every modality in one network, trained end to end (docs/project_plan.md §10).

Modalities (any non-empty subset, one argument: FusionSpec.modalities):
- tabular: the 82 Gold inputs, preprocessed by TabularPrep (fitted on training rows only),
  through a small MLP;
- rotation: the aircraft's earlier legs in its current chain through the Phase 3 GRU
  (neural.RotationEncoder);
- text: 4 slots (origin / destination METAR and TAF), decoded sentences, frozen MiniLM cache;
- radar: 2 slots (origin / destination), frozen ResNet18 cache.
FusionSpec.no_destination removes the destination weather: every x_d_ input and the destination
text and radar slots. FusionSpec.drop_sources removes a whole source: its slots and its tabular
inputs (leaving out the text or radar modality alone removes the slots only; the parsed numbers
stay among the tabular inputs). The text form and the image encoder are the ones the encoder
rule chose.

The tabular MLP and the GRU are trained together with the fusion head. Their saved Phase 3
embeddings are never used: they were trained on the labels of the same flights, so a head
trained on top of them would learn from over-fitted inputs. Text and radar stay frozen (no
label inside); each slot gets a small trainable projection. A missing slot is masked (zero
vector, presence flag 0); it is never an empty text or a blank image.

Memory: each embedding table stays one row per unit (one table per cache, on the GPU); every
flight only holds the row number of each slot, and a batch gathers its rows. No per-flight copy
of an embedding is ever built.

Modality dropout, training only: per flight, the text block and the radar block are each hidden
with probability 0.15 (fixed, not tuned), independently, both sides at once. A hidden block is
a whole SOURCE, as in a real outage: the radar block = the 2 radar slots + every tabular radar
input (x_o_radar_*, x_d_radar_*); the text block = the 4 text slots + every tabular METAR and
TAF input. The hidden tabular inputs take exactly the values Gold writes for a missing source
(missing_value) and are encoded by the fitted TabularPrep (missing flags 1, training fills):
that encoding is the same for every flight, so it is computed once (hidden_encoding) and
written over the source's columns of the hidden flights. Nothing is hidden outside training,
except on purpose for an outage check (FusionNet.force_hide, score_hidden).

Heads: minutes (L1), late >= 15 min (binary cross-entropy), next-leg minutes (L1 on the
next_label_ok rows only, masked elsewhere). Loss = L1 / training MAE of the median + BCE +
next-leg L1 / its training MAE of the median. Training rule of neural.fit: AdamW, early stopping
on the validation loss, the weights of the best epoch kept.

Architectures:
- late: the tokens concatenated with their presence flags -> MLP;
- cross_attention: one token per slot (tabular 1, rotation 1, text 4, radar 2) + a learned
  summary token, 2 transformer layers, missing slots left out of the attention (padding mask);
  the summary token feeds the heads;
- gated: one vector per modality, a learned weight per modality and flight (softmax over the
  modalities present), weighted sum -> MLP; the average weights are saved.

Usage (repo root, inside the venv):
    python -m src.models.fusion --arch late --seed 2026
    python -m src.models.fusion --arch cross_attention --seed 2027
    python -m src.models.fusion --arch gated --modalities tabular text --no-destination
    python -m src.models.fusion --arch cross_attention --drop-source radar
    python -m src.models.fusion --outage-of p4_late_s2026_v2 --hide radar
        (scores a saved model on validation with a whole source hidden on every flight)
Writes <results_dir>/<run>/ (metrics.json, predictions.parquet, settings.json, inputs.json,
model.pt) and one MLflow run in the experiment phase4_fusion. Run names end in _v2 (the
whole-source dropout); the first runs, without suffix, hid the slots only. Refuses to start
until the fusion rule is written in docs/learning_log.md. Training and validation months only:
the test months stay locked.
"""
from __future__ import annotations

import argparse
import gc
import json
import shutil
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import torch
from torch import nn

from src.ingest.utils import load_config
from src.models import data, embed, metrics, neural, report, rotation, rules, units
from src.models.tabular import TabularPrep
from src.models.tracking import PeakMemory, mlflow_setup, process_peak_gb, run_dir
from src.models.train_baselines import (
    KEYS,
    _finite,
    _mlflow_params,
    check_windows,
    group_metrics,
    say,
    score_metrics,
    to_json,
)
from src.models.train_unimodal import GRU_HIDDEN, encoder_check
from src.transform.silver_io import Timer, months_between

EXPERIMENT = "phase4_fusion"
MODALITIES = ("tabular", "rotation", "text", "radar")
SHORT = {"tabular": "tab", "rotation": "rot", "text": "text", "radar": "radar"}
ARCHITECTURES = ("late", "cross_attention", "gated")
TEXT_FORM = "decoded"          # encoder rule + addendum 1 (docs/project_plan.md §23)
RADAR_ENCODER = "resnet18"     # encoder rule + addendum 2: no image challenger passed
TEXT_SLOTS = (("o_metar", "metar"), ("o_taf", "taf"), ("d_metar", "metar"), ("d_taf", "taf"))
RADAR_SLOTS = (("o_radar", "radar"), ("d_radar", "radar"))
SEEDS = (2026, 2027, 2028)
DECISION_SEED = 2026           # the fusion rule decides on this seed; the others show the spread
VERSION = 2                    # 2 = whole-source dropout (run names _v2); 1 = slots only
# a hidden block = one whole source: its slots (modality) and its tabular inputs (prefixes)
BLOCKS = ("text", "radar")
BLOCK_PREFIXES = {"text": ("x_o_metar", "x_d_metar", "x_o_taf", "x_d_taf"),
                  "radar": ("x_o_radar", "x_d_radar")}
LABEL_COLS = ["y_dep_delay", "y_dep_del15"]
NEXT_COLS = ["y_next_dep_delay", "y_next_dep_del15", "next_label_ok"]
DEFAULTS = {"tabular_hidden": [512, 256], "hidden": [256], "token_dim": 128, "heads": 4,
            "layers": 2, "dropout": 0.1, "modality_dropout": 0.15, "lr": 1e-3,
            "batch_size": 4096, "weight_decay": 1e-4, "max_epochs": neural.MAX_EPOCHS,
            "patience": neural.PATIENCE}


# ---- what a model sees --------------------------------------------------------------------------

@dataclass(frozen=True)
class FusionSpec:
    """The inputs of one fusion model: a non-empty subset of MODALITIES (kept in MODALITIES
    order), whether the destination weather is removed, and which whole sources are removed.

    drop_sources (subset of BLOCKS): a removed source loses its slots AND its tabular inputs
    (radar: x_o_radar_* / x_d_radar_*; text: every METAR and TAF input), as if it never
    existed. Without it, leaving out the text or radar modality removes the slots only and the
    parsed numbers stay among the tabular inputs. A removed source is taken out of
    `modalities`; it needs the tabular modality (otherwise it would only repeat a subset)."""
    modalities: tuple[str, ...] = MODALITIES
    no_destination: bool = False
    drop_sources: tuple[str, ...] = ()

    def __post_init__(self):
        chosen = tuple(self.modalities)
        unknown = sorted(set(chosen) - set(MODALITIES))
        if not chosen or unknown or len(set(chosen)) != len(chosen):
            raise ValueError(f"modalities must be a non-empty subset of {MODALITIES} without "
                             f"repeats, got {chosen}")
        dropped = tuple(self.drop_sources)
        if set(dropped) - set(BLOCKS) or len(set(dropped)) != len(dropped):
            raise ValueError(f"drop_sources must be a subset of {BLOCKS} without repeats, got "
                             f"{dropped}")
        if dropped and "tabular" not in chosen:
            raise ValueError("removing a whole source needs the tabular modality (its inputs "
                             "are what is removed next to the slots)")
        object.__setattr__(self, "drop_sources", tuple(b for b in BLOCKS if b in dropped))
        object.__setattr__(self, "modalities", tuple(m for m in MODALITIES if m in chosen
                                                     and m not in dropped))

    @property
    def slots(self) -> list[tuple[str, str, str]]:
        """(slot, embedding table, modality) of the text and radar slots, in a fixed order."""
        out = []
        for modality, slots in (("text", TEXT_SLOTS), ("radar", RADAR_SLOTS)):
            if modality in self.modalities:
                out += [(slot, table, modality) for slot, table in slots
                        if not (self.no_destination and slot.startswith("d_"))]
        return out

    def full_modalities(self) -> tuple[str, ...]:
        """MODALITIES without the removed sources: the modalities a model 'with everything
        left' has."""
        return tuple(m for m in MODALITIES if m not in self.drop_sources)

    def label(self) -> str:
        name = ("all modalities" if self.modalities == MODALITIES
                else " + ".join(self.modalities))
        if self.drop_sources:
            removed = ("weather sources" if self.drop_sources == BLOCKS
                       else f"{self.drop_sources[0]} source")
            name += f", {removed} removed"
        return name + (", no destination weather" if self.no_destination else "")


def default_run_name(arch: str, spec: FusionSpec, seed: int, version: int = VERSION) -> str:
    """p4_<arch>[_<modalities>][_drop_<sources>][_no_dest]_s<seed>[_v<version>], e.g.
    p4_late_s2026_v2, p4_gated_tab+text_s2027_v2, p4_cross_attention_drop_radar_s2026_v2 (the
    modalities are named only when some are left out beyond the removed sources; version 1, the
    slots-only dropout, has no suffix)."""
    parts = ["p4", arch]
    if spec.modalities != spec.full_modalities():
        parts.append("+".join(SHORT[m] for m in spec.modalities))
    if spec.drop_sources:
        parts.append("drop_" + "+".join(spec.drop_sources))
    if spec.no_destination:
        parts.append("no_dest")
    parts.append(f"s{seed}")
    return "_".join(parts) + (f"_v{version}" if version > 1 else "")


def spec_of(settings: dict) -> FusionSpec:
    """The FusionSpec of a saved run (settings.json; runs saved before drop_sources existed
    have none)."""
    return FusionSpec(tuple(settings["modalities"]), bool(settings["no_destination"]),
                      tuple(settings.get("drop_sources") or ()))


# ---- a missing source, as Gold writes it --------------------------------------------------------

def block_of(column: str) -> str | None:
    """The source block ('text' / 'radar') of a tabular input, None for the others."""
    for block, prefixes in BLOCK_PREFIXES.items():
        if column.startswith(prefixes):
            return block
    return None


def missing_value(column: str) -> float:
    """The value of a source input when the source is missing, as sql/gold/gold.sql writes it
    (checked on the label_ok rows of the training and validation months): radar -> n_frames 0
    and every other radar number NULL; METAR -> metar_ok False and every other METAR column
    NULL; TAF -> taf_covered False and every other TAF column NULL (the TAF kind too)."""
    if block_of(column) is None:
        raise ValueError(f"{column} is not a radar, METAR or TAF input")
    if column.endswith(("_radar_n_frames", "_metar_ok", "_taf_covered")):
        return 0.0                                     # 0 frames / False
    return np.nan


def hide_source(rows: pd.DataFrame, block: str, mask=None) -> pd.DataFrame:
    """A copy of `rows` with every input of one source set to its missing value on the rows of
    `mask` (all rows by default): what Gold would hold if that source had been out."""
    out = rows.copy()
    hide = np.ones(len(out), dtype=bool) if mask is None else np.asarray(mask, dtype=bool)
    for col in [c for c in out.columns if block_of(c) == block]:
        out[col] = out[col].where(~hide, missing_value(col))
    return out


def hidden_encoding(prep: TabularPrep, block: str) -> dict:
    """Where and with what a missing source appears in the encoded tabular arrays: one row with
    every input of the block at its missing value, encoded by the fitted prep (its own fills,
    clip ranges, scales and flags). Same for every flight, so computed once.
    Returns {'numbers': positions in prep.numeric_names, 'number_values', 'codes': positions in
    prep.categorical, 'code_values'}."""
    row = pd.DataFrame({c: pd.Series([missing_value(c) if block_of(c) == block else np.nan],
                                     dtype="object" if c in prep.categorical else "float64")
                        for c in [*prep.numeric, *prep.categorical]})
    numbers, codes = prep.numbers(row)[0], prep.codes(row)[0]
    num_idx = [j for j, name in enumerate(prep.numeric_names)
               if block_of(name.split("__")[0]) == block]
    code_idx = [j for j, col in enumerate(prep.categorical) if block_of(col) == block]
    return {"numbers": num_idx, "number_values": [float(numbers[j]) for j in num_idx],
            "codes": code_idx, "code_values": [int(codes[j]) for j in code_idx]}


def hidden_input_names(prep: TabularPrep | None) -> dict:
    """{block: the encoded tabular columns a hidden source overwrites} (logged with each run)."""
    if prep is None:
        return {}
    out = {}
    for block in BLOCKS:
        h = hidden_encoding(prep, block)
        out[block] = ([prep.numeric_names[j] for j in h["numbers"]]
                      + [prep.categorical[j] for j in h["codes"]])
    return out


def fusion_features(train_rows: pd.DataFrame, spec: FusionSpec) -> tuple[list[str], list[str]]:
    """(tabular inputs, constant inputs dropped): the Phase 2 inputs, minus every x_d_ input
    when the destination weather is removed and minus every input of a removed source."""
    removed = [c for c in data.FEATURES
               if (spec.no_destination and c.startswith("x_d_"))
               or block_of(c) in spec.drop_sources]
    return data.model_features(train_rows, drop=removed)


# ---- the network --------------------------------------------------------------------------------

def mlp(width: int, hidden, out: int, dropout: float, last_relu: bool) -> nn.Sequential:
    """Linear -> ReLU -> Dropout for each hidden size, then Linear(out) (+ ReLU)."""
    layers, previous = [], width
    for size in hidden:
        layers += [nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)]
        previous = size
    layers.append(nn.Linear(previous, out))
    if last_relu:
        layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def draw_keep(n: int, active, p: float, training: bool, device,
              force_hide=()) -> torch.Tensor:
    """Modality dropout: (n, len(BLOCKS)) 1 = keep, 0 = hide. In training only, each active
    block (a source the model has inputs of) of each flight is hidden with probability p,
    independently per block. Outside training nothing is hidden, except the blocks named in
    force_hide (hidden on every flight: the outage check)."""
    keep = torch.ones(n, len(BLOCKS), device=device)
    for j, block in enumerate(BLOCKS):
        if training and p > 0 and active[j]:
            keep[:, j] = (torch.rand(n, device=device) >= p).float()
        if block in force_hide:
            keep[:, j] = 0.0
    return keep


def apply_hidden(numbers: torch.Tensor | None, codes: torch.Tensor | None, keep: torch.Tensor,
                 hidden: dict) -> tuple:
    """Write the encoded missing-source values (hidden_encoding) over the inputs of each hidden
    block, on the flights where keep is 0. Other inputs and flights are unchanged; the input
    tensors are never modified in place."""
    for j, block in enumerate(BLOCKS):
        h = hidden.get(block)
        if not h:
            continue
        hide = (keep[:, j] == 0).unsqueeze(1)
        if numbers is not None and h["numbers"]:
            values = torch.tensor(h["number_values"], dtype=numbers.dtype, device=numbers.device)
            numbers = numbers.clone()
            numbers[:, h["numbers"]] = torch.where(hide, values, numbers[:, h["numbers"]])
        if codes is not None and h["codes"]:
            values = torch.tensor(h["code_values"], dtype=codes.dtype, device=codes.device)
            codes = codes.clone()
            codes[:, h["codes"]] = torch.where(hide, values, codes[:, h["codes"]])
    return numbers, codes


class FusionNet(nn.Module):
    """Tokens (one per modality part, all token_dim wide) -> fusion (late / cross_attention /
    gated) -> MLP -> embedding -> three heads (minutes, late >= 15 min, next-leg minutes).

    Token order: tabular (if selected), rotation (if selected), then the text and radar slots of
    spec.slots. Each token is layer-normalised and multiplied by its presence (0 = missing or
    hidden by modality dropout), so a missing part never adds anything.

    hidden_tabular = {block: hidden_encoding(prep, block)}: what a hidden source writes over the
    tabular inputs. A block is drawn when the model has any input of that source (slots or
    tabular inputs); the same draw hides both."""

    def __init__(self, arch: str, spec: FusionSpec, slot_dims, *, n_numbers: int = 0,
                 cardinalities=(), sequence: nn.Module | None = None, median: float = 0.0,
                 late_rate: float = 0.2, next_median: float = 0.0, token_dim: int = 128,
                 tabular_hidden=(512, 256), hidden=(256,), dropout: float = 0.1,
                 modality_dropout: float = 0.15, heads: int = 4, layers: int = 2,
                 hidden_tabular: dict | None = None):
        super().__init__()
        if arch not in ARCHITECTURES:
            raise ValueError(f"unknown architecture {arch!r}: one of {ARCHITECTURES}")
        slots = spec.slots
        if len(slot_dims) != len(slots):
            raise ValueError(f"{len(slots)} slots but {len(slot_dims)} slot widths")
        has_tab = "tabular" in spec.modalities
        if has_tab != bool(n_numbers or len(cardinalities)):
            raise ValueError("tabular inputs are given exactly when the tabular modality is on")
        if ("rotation" in spec.modalities) != (sequence is not None):
            raise ValueError("the rotation GRU is given exactly when the rotation modality is on")
        d = token_dim
        self.arch, self.spec, self.modality_dropout = arch, spec, modality_dropout
        slot_modality = [m for _, _, m in slots]
        self.slot_block = [BLOCKS.index(m) for m in slot_modality]
        self.hidden = {block: h for block, h in (hidden_tabular or {}).items()
                       if has_tab and (h["numbers"] or h["codes"])}
        self.active = [block in slot_modality or block in self.hidden for block in BLOCKS]
        self.force_hide: set[str] = set()      # outage check only (score_hidden)
        self.token_modality = (["tabular"] * has_tab + ["rotation"] * (sequence is not None)
                               + slot_modality)
        self.token_names = (["tabular"] * has_tab + ["rotation"] * (sequence is not None)
                            + [s for s, _, _ in slots])
        # encoders: each part -> one d-wide vector
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, neural.embedding_dim(card), padding_idx=0)
            for card in cardinalities)
        self.tabular = (mlp(n_numbers + sum(e.embedding_dim for e in self.embeddings),
                            tabular_hidden, d, dropout, last_relu=False) if has_tab else None)
        self.sequence = sequence
        self.rotation_proj = nn.Linear(sequence.out_dim, d) if sequence is not None else None
        self.slot_proj = nn.ModuleList(
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, d), nn.ReLU(), nn.Dropout(dropout))
            for dim in slot_dims)
        n_tokens = len(self.token_names)
        self.token_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_tokens))
        # fusion
        if arch == "late":
            fused = n_tokens * d + (n_tokens - int(has_tab))     # + a flag per optional token
        elif arch == "cross_attention":
            self.summary = nn.Parameter(torch.zeros(1, 1, d))
            self.token_type = nn.Parameter(torch.zeros(1, n_tokens + 1, d))
            nn.init.normal_(self.summary, std=0.02)
            nn.init.normal_(self.token_type, std=0.02)
            layer = nn.TransformerEncoderLayer(d, heads, 2 * d, dropout, batch_first=True,
                                               norm_first=True)
            self.encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.final_norm = nn.LayerNorm(d)
            fused = d
        else:
            self.gate_modalities = list(spec.modalities)
            self.gate_cols = [[j for j, m in enumerate(self.token_modality) if m == modality]
                              for modality in self.gate_modalities]
            self.group_proj = nn.ModuleDict()            # text / radar slots -> one vector
            for modality, cols in zip(self.gate_modalities, self.gate_cols, strict=True):
                if modality in ("text", "radar"):
                    k = len(cols)
                    self.group_proj[modality] = nn.Sequential(nn.Linear(k * d + k, d),
                                                              nn.LayerNorm(d))
            n_mod = len(self.gate_modalities)
            self.gate = nn.Linear(n_mod * d + n_mod, n_mod)
            fused = d
        self.trunk = mlp(fused, hidden, neural.EMB_DIM, dropout, last_relu=True)
        self.minutes = nn.Linear(neural.EMB_DIM, 1)
        self.late = nn.Linear(neural.EMB_DIM, 1)
        self.next_minutes = nn.Linear(neural.EMB_DIM, 1)
        with torch.no_grad():          # start from the constant model
            self.minutes.bias.fill_(median)
            self.late.bias.fill_(float(np.log(late_rate / (1 - late_rate))))
            self.next_minutes.bias.fill_(next_median)

    def tokens(self, b: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """(tokens (n, n_tokens, d), presence (n, n_tokens) 0/1)."""
        n, device = len(b["y_delay"]), b["y_delay"].device
        keep = draw_keep(n, self.active, self.modality_dropout, self.training, device,
                         self.force_hide)
        tokens, present = [], []
        if self.tabular is not None:
            numbers, codes = apply_hidden(b.get("numbers"), b.get("codes"), keep, self.hidden)
            parts = [numbers] if numbers is not None else []
            parts += [table(codes[:, j]) for j, table in enumerate(self.embeddings)]
            tokens.append(self.tabular(torch.cat(parts, dim=1)))
            present.append(torch.ones(n, device=device))
        if self.sequence is not None:
            vector, here = self.sequence(b)
            tokens.append(self.rotation_proj(vector))
            present.append(here)
        if len(self.slot_proj):
            slot_present = b["present"] * keep[:, self.slot_block]   # same draw as the tabular
            for s, proj in enumerate(self.slot_proj):
                tokens.append(proj(b["slots"][s]))
                present.append(slot_present[:, s])
        present = torch.stack(present, dim=1)
        tokens = torch.stack([norm(t) for norm, t in zip(self.token_norm, tokens, strict=True)],
                             dim=1)
        return tokens * present.unsqueeze(2), present

    def modality_vectors(self, tokens, present) -> tuple[torch.Tensor, torch.Tensor]:
        """Gated fusion: (one vector per modality (n, n_mod, d), modality present (n, n_mod)).
        Text and radar: their slots + presence flags -> one vector; present if any slot is."""
        vectors, here = [], []
        for modality, cols in zip(self.gate_modalities, self.gate_cols, strict=True):
            if modality in self.group_proj:
                p = present[:, cols]
                v = self.group_proj[modality](torch.cat([tokens[:, cols].flatten(1), p], 1))
                h = p.amax(dim=1)
            else:
                v, h = tokens[:, cols[0]], present[:, cols[0]]
            vectors.append(v * h.unsqueeze(1))
            here.append(h)
        return torch.stack(vectors, dim=1), torch.stack(here, dim=1)

    def fuse(self, tokens, present) -> tuple[torch.Tensor, dict]:
        """The fused vector of each flight (+ the gate weights of the gated fusion)."""
        if self.arch == "late":
            optional = present[:, 1:] if self.tabular is not None else present
            return torch.cat([tokens.flatten(1), optional], dim=1), {}
        if self.arch == "cross_attention":
            n = len(tokens)
            x = torch.cat([self.summary.expand(n, -1, -1), tokens], dim=1) + self.token_type
            ignore = torch.cat([torch.zeros(n, 1, dtype=torch.bool, device=x.device),
                                present == 0], dim=1)        # the summary token is never ignored
            out = self.encoder(x, src_key_padding_mask=ignore)
            return self.final_norm(out[:, 0]), {}
        vectors, here = self.modality_vectors(tokens, present)
        scores = self.gate(torch.cat([vectors.flatten(1), here], dim=1))
        weights = torch.softmax(scores.masked_fill(here == 0, -1e9), dim=1) * here
        weights = weights / weights.sum(dim=1, keepdim=True).clamp(min=1e-9)  # none present -> 0
        return (weights.unsqueeze(2) * vectors).sum(dim=1), {"weights": weights, "here": here}

    def embed(self, b: dict) -> tuple[torch.Tensor, dict]:
        tokens, present = self.tokens(b)
        fused, info = self.fuse(tokens, present)
        return self.trunk(fused), info

    def forward(self, b: dict):
        emb, _ = self.embed(b)
        return (self.minutes(emb).squeeze(1), self.late(emb).squeeze(1),
                self.next_minutes(emb).squeeze(1))


# ---- loss, predictions, validation scores -------------------------------------------------------

def fusion_loss(net: FusionNet, b: dict, scales: dict) -> torch.Tensor:
    """L1 / scale + BCE + next-leg L1 / scale, the next-leg part on next_ok rows only (mean over
    the labelled rows of the batch; 0 when the batch has none)."""
    minutes, logit, nxt = net(b)
    l1 = (minutes - b["y_delay"]).abs().mean() / scales["mae"]
    bce = nn.functional.binary_cross_entropy_with_logits(logit, b["y_late"])
    ok = b["next_ok"]
    err = torch.where(ok > 0, (nxt - b["y_next"]).abs(), torch.zeros_like(nxt))
    return l1 + bce + err.sum() / ok.sum().clamp(min=1.0) / scales["next_mae"]


@torch.no_grad()
def predict(net: FusionNet, arrays: neural.Arrays, tables: neural.Tables | None,
            dev: torch.device, batch_size: int = 16384) -> dict:
    """{'minutes', 'prob', 'next'} for every row in order (+ 'weights' / 'here' of the gated
    fusion: (n, n_modalities))."""
    net.eval()
    out: dict[str, list] = {"minutes": [], "prob": [], "next": [], "weights": [], "here": []}
    for start in range(0, len(arrays), batch_size):
        idx = np.arange(start, min(start + batch_size, len(arrays)))
        emb, info = net.embed(neural.batch(arrays, idx, tables, dev))
        out["minutes"].append(net.minutes(emb).squeeze(1).cpu().numpy())
        out["prob"].append(torch.sigmoid(net.late(emb).squeeze(1)).cpu().numpy())
        out["next"].append(net.next_minutes(emb).squeeze(1).cpu().numpy())
        for key in ("weights", "here"):
            if key in info:
                out[key].append(info[key].cpu().numpy())
    return {k: np.concatenate(v) for k, v in out.items() if v}


def fusion_scores(net: FusionNet, arrays: neural.Arrays, tables, dev, scales: dict) -> dict:
    """The validation loss used for early stopping (same parts as fusion_loss) + MAE, ROC-AUC
    and next-leg MAE."""
    p = predict(net, arrays, tables, dev)
    y15 = arrays.y_late
    prob = np.clip(p["prob"], 1e-7, 1 - 1e-7)
    bce = float(-np.mean(y15 * np.log(prob) + (1 - y15) * np.log(1 - prob)))
    mae = metrics.mae(arrays.y_delay, p["minutes"])
    ok = arrays.next_ok > 0
    next_mae = metrics.mae(arrays.y_next, p["next"], ok) if ok.any() else 0.0
    return {"loss": mae / scales["mae"] + bce + next_mae / scales["next_mae"], "mae": mae,
            "roc_auc": metrics.roc_auc(y15, p["prob"]), "bce": bce, "next_mae": next_mae}


# ---- the data of one run (staged: each big table is freed as soon as it is used) ----------------

@dataclass
class Prepared:
    train: neural.Arrays | None                    # None when a saved model is only scored
    evaluate: neural.Arrays
    preds: pd.DataFrame                    # evaluation rows: KEYS + labels
    tables: dict = field(default_factory=dict)     # embedding table -> tensor on the device
    tab_prep: TabularPrep | None = None
    seq_prep: rotation.SequencePrep | None = None
    features: list = field(default_factory=list)
    constant: list = field(default_factory=list)
    constants: dict = field(default_factory=dict)
    counts: dict = field(default_factory=dict)


def release_memory() -> None:
    """Give freed memory back to the system: Arrow's allocator keeps it after a read (about
    4 GB after reading the training rows), which numpy and torch cannot reuse."""
    gc.collect()
    pa.default_memory_pool().release_unused()


def read_rows(cfg: dict, window: tuple[str, str], with_features: bool,
              allow_test: bool = False) -> pd.DataFrame:
    """label_ok rows of a window: all inputs (tabular on) or only labels + identifiers.

    Read one month at a time (same rows, same order as one read of the window): one big read
    needs about five times the memory of the result. The text inputs get one shared, sorted
    category list (the list one read would build), so the months can be joined. allow_test:
    only the test scoring of Phase 4 part 3 (src/models/test_scoring.py) lifts the test lock."""
    parts = []
    for month in months_between(*window):
        if with_features:
            parts.append(data.load_rows(cfg, month, month, allow_test=allow_test))
        else:
            parts.append(data.read_label_ok(cfg, month, month,
                                            [*data.LABELS, *data.LABEL_FILTERS, *data.META],
                                            allow_test=allow_test))
        release_memory()
    for col in parts[0].columns:
        if isinstance(parts[0][col].dtype, pd.CategoricalDtype):
            levels = sorted(set().union(*(p[col].cat.categories for p in parts)))
            for p in parts:
                p[col] = p[col].cat.set_categories(levels)
    rows = pd.concat(parts, ignore_index=True)
    del parts
    release_memory()
    return rows


def label_constants(rows: pd.DataFrame) -> dict:
    """Training medians, late share and MAE scales of the two minutes heads."""
    y = rows["y_dep_delay"]
    median = rules.constant_delay(y)
    y_next = rows.loc[rows["next_label_ok"], "y_next_dep_delay"]
    next_median = rules.constant_delay(y_next)
    return {"median_delay_min": median, "late_rate": rules.constant_rate(rows["y_dep_del15"]),
            "mae_scale": metrics.mae(y, np.full(len(y), median)),
            "next_median_delay_min": next_median, "next_rows": int(len(y_next)),
            "next_mae_scale": metrics.mae(y_next, np.full(len(y_next), next_median))}


def base_arrays(rows: pd.DataFrame, prep: TabularPrep | None) -> neural.Arrays:
    """Labels (+ the tabular numbers and codes) of some rows. The next-leg delay is 0 where
    next_label_ok is False: masked by next_ok, never NaN (a NaN would poison the gradients)."""
    ok = rows["next_label_ok"].to_numpy(dtype=bool)
    y_next = rows["y_next_dep_delay"].to_numpy(dtype=np.float32)
    if np.isnan(y_next[ok]).any():
        raise ValueError("a next_label_ok row has no next-leg delay")
    codes = None
    if prep is not None and prep.categorical:
        codes = prep.codes(rows)
        if codes.max(initial=0) >= np.iinfo(np.int16).max:
            raise ValueError("too many category levels for int16 codes")
        codes = codes.astype(np.int16)
    return neural.Arrays(
        y_delay=rows["y_dep_delay"].to_numpy(np.float32),
        y_late=rows["y_dep_del15"].to_numpy(np.float32),
        numbers=prep.numbers(rows) if prep is not None and prep.numeric else None,
        codes=codes, y_next=np.where(ok, y_next, 0.0).astype(np.float32),
        next_ok=ok.astype(np.float32))


LEG_TEXT = ["leg_status", "origin", "dest"]


def fit_sequences(cfg: dict, train: tuple[str, str]) -> rotation.SequencePrep:
    """SequencePrep fitted on the legs of the training months. Every leg of those months
    belongs to a training flight (sequence_arrays checks it), so this is exactly the Phase 3
    fit on the training flights' legs."""
    legs = rotation.read_legs(cfg, months_between(*train), [*LEG_TEXT, *rotation.LEG_NUMBERS],
                              dictionary=LEG_TEXT)
    return rotation.SequencePrep.fit(legs)


def sequence_arrays(cfg: dict, prep: rotation.SequencePrep, keys: np.ndarray,
                    window: tuple[str, str], allow_test: bool = False):
    """The GRU arrays of the flights `keys`, filled one month at a time (low memory). Stops if a
    leg of the window has no flight among `keys` (the rows and the legs must agree)."""
    index = pd.Index(keys)
    if not index.is_unique:
        raise ValueError("flight keys must be unique")
    out = prep.empty(len(index))
    read = written = 0
    for month in months_between(*window):
        legs = rotation.read_legs(cfg, [month], ["id_flight_key", "seq_pos", *LEG_TEXT,
                                                 *rotation.LEG_NUMBERS], dictionary=LEG_TEXT,
                                  allow_test=allow_test)
        read += len(legs)
        written += prep.fill(index, legs, *out)
    if written != read:
        raise ValueError(f"{read - written:,} legs of {window} have no flight among the rows")
    return out


def to_device(matrix: np.ndarray, dev: torch.device, chunk: int = 200_000) -> torch.Tensor:
    """A float16 matrix copied to the device in chunks (never a second full copy in RAM)."""
    out = torch.empty(matrix.shape, dtype=torch.float16, device=dev)
    for start in range(0, len(matrix), chunk):
        part = np.array(matrix[start:start + chunk], dtype=np.float16)  # the cache is read-only
        out[start:start + chunk] = torch.from_numpy(part).to(dev)
    return out


def _batch_embeddings(column: pa.FixedSizeBinaryArray, dim: int) -> np.ndarray:
    """(n, dim) float16 view of one Arrow batch of the emb column (offset-aware)."""
    width = 2 * dim
    raw = np.frombuffer(column.buffers()[1], dtype=np.uint8)
    raw = raw[column.offset * width:(column.offset + len(column)) * width]
    return raw.view(np.float16).reshape(len(column), dim)


def stream_to_device(paths, dev: torch.device, batch_size: int = 65_536
                     ) -> tuple[pa.Array, torch.Tensor]:
    """(unit keys, (n, dim) float16 tensor on the device) of embedding cache files, read batch by
    batch straight to the device: the matrix never sits whole in RAM. Same rows, same order as
    embed.read_embeddings."""
    paths = [str(p) for p in paths]
    if not paths:
        raise FileNotFoundError("no embedding file to read")
    keys = pq.read_table(paths, columns=["unit_key"]).column("unit_key").combine_chunks()
    dim = int(pq.read_schema(paths[0]).metadata[b"emb_dim"])
    out = torch.empty((len(keys), dim), dtype=torch.float16, device=dev)
    start = 0
    for path in paths:
        for batch in pq.ParquetFile(path).iter_batches(batch_size=batch_size, columns=["emb"]):
            part = _batch_embeddings(batch.column(0), dim)
            out[start:start + len(part)] = torch.from_numpy(part.copy()).to(dev)
            start += len(part)
    if start != len(keys):
        raise ValueError(f"{start:,} embeddings for {len(keys):,} unit keys")
    return keys.cast(pa.large_string()), out


def table_to_device(cfg: dict, table: str, dev: torch.device
                    ) -> tuple[pa.Array, np.ndarray, torch.Tensor]:
    """(unit keys, row of each unit in the table, (rows, dim) float16 tensor on the device) of
    one frozen cache: 'metar' / 'taf' (decoded sentences, MiniLM; identical texts share a row)
    or 'radar' (ResNet18, one row per unit, streamed)."""
    if table in ("metar", "taf"):
        row_of_unit, matrix = embed.text_table(cfg, table, TEXT_FORM)
        keys = pa.array(row_of_unit.index.to_numpy(dtype=object), type=pa.large_string())
        return keys, row_of_unit.to_numpy(dtype=np.int64), to_device(matrix, dev)
    if table == "radar":
        files = sorted(embed.radar_cache_dir(cfg, RADAR_ENCODER).glob("part_*.parquet"))
        keys, tensor = stream_to_device(files, dev)
        return keys, np.arange(len(keys), dtype=np.int64), tensor
    raise ValueError(f"unknown embedding table {table!r}")


def _chunked(values) -> pa.ChunkedArray:
    return values if isinstance(values, pa.ChunkedArray) else pa.chunked_array([values])


def flight_positions(unit_flights, keys: np.ndarray) -> pa.Array:
    """Position of each flight of `keys` in the flight_units key column (Arrow join, no Python
    string per row). Stops if a flight is missing there."""
    unit_flights = _chunked(unit_flights).combine_chunks().cast(pa.large_string())
    position = pc.index_in(pa.array(keys, type=pa.large_string()), value_set=unit_flights)
    if position.null_count:
        raise ValueError(f"{position.null_count:,} flights are not in flight_units.parquet: run "
                         "python -m src.models.units again")
    return position


def unit_rows(unit, unit_keys: pa.Array, rows_of_unit: np.ndarray, slot: str) -> np.ndarray:
    """Row in the embedding table of each unit key (NULL unit -> -1 = masked). Stops if a unit
    has no cached embedding."""
    unit = _chunked(unit).cast(pa.large_string())
    found = pc.index_in(unit, value_set=unit_keys)
    missing = pc.sum(pc.and_(pc.is_valid(unit), pc.is_null(found))).as_py() or 0
    if missing:
        raise ValueError(f"{missing:,} {slot} units have no cached embedding")
    pos = pc.fill_null(found, -1).to_numpy()
    return np.where(pos >= 0, rows_of_unit[np.maximum(pos, 0)], -1).astype(np.int32)


def slot_rows(flight_units: pa.Table, keys: np.ndarray, slots, maps: dict) -> np.ndarray:
    """(n, n_slots) int32: the row of each flight's unit in its embedding table, -1 = masked,
    from a table holding id_flight_key and the slot columns."""
    position = flight_positions(flight_units["id_flight_key"], keys)
    out = np.empty((len(keys), len(slots)), dtype=np.int32)
    for j, (slot, table, _) in enumerate(slots):
        out[:, j] = unit_rows(flight_units[slot].take(position), *maps[table], slot)
    return out


def flight_slot_rows(cfg: dict, key_sets, slots, maps: dict) -> list[np.ndarray]:
    """slot_rows for several sets of flights, reading flight_units.parquet one slot column at a
    time (low memory)."""
    path = units.units_dir(cfg) / "flight_units.parquet"
    flights = pq.read_table(path, columns=["id_flight_key"]).column("id_flight_key")
    positions = [flight_positions(flights, keys) for keys in key_sets]
    del flights
    out = [np.empty((len(keys), len(slots)), dtype=np.int32) for keys in key_sets]
    for j, (slot, table, _) in enumerate(slots):
        column = pq.read_table(path, columns=[slot]).column(slot)
        for rows, position in zip(out, positions, strict=True):
            rows[:, j] = unit_rows(column.take(position), *maps[table], slot)
        del column
        release_memory()
    return out


def prepare(cfg: dict, spec: FusionSpec, train: tuple[str, str], evaluate: tuple[str, str],
            dev: torch.device, log=say, fitted: dict | None = None) -> Prepared:
    """Every array of one run. Order chosen for memory: training rows -> arrays (rows freed),
    evaluation rows, rotation legs month by month, then the embedding tables (straight to the
    device) and each flight's row numbers.

    fitted = the preprocessing of a saved run ({'tab_prep', 'seq_prep', 'constants',
    'features', 'constant'}): the training rows are then not read at all and only the
    evaluation arrays are built (Prepared.train is None), to score a saved model."""
    with_features = "tabular" in spec.modalities
    windows = []                                  # (arrays, flight keys, months) to fill
    arrays_train, counts = None, {}
    if fitted is None:
        rows = read_rows(cfg, train, with_features)
        features, constant, tab_prep = [], [], None
        if with_features:
            features, constant = fusion_features(rows, spec)
            tab_prep = TabularPrep.fit(rows, features)
        constants = label_constants(rows)
        windows.append((base_arrays(rows, tab_prep), rows["id_flight_key"].to_numpy(dtype=object),
                        train))
        arrays_train = windows[0][0]
        del rows
        release_memory()
        seq_prep = None
    else:
        tab_prep, seq_prep = fitted["tab_prep"], fitted["seq_prep"]
        constants, features, constant = (fitted["constants"], fitted["features"],
                                         fitted["constant"])
    rows = read_rows(cfg, evaluate, with_features)
    arrays_eval = base_arrays(rows, tab_prep)
    windows.append((arrays_eval, rows["id_flight_key"].to_numpy(dtype=object), evaluate))
    preds = rows[KEYS + LABEL_COLS + NEXT_COLS].copy()
    del rows
    release_memory()
    log(f"rows: train {0 if arrays_train is None else len(arrays_train):,}, evaluation "
        f"{len(arrays_eval):,} | tabular inputs {len(features)} -> "
        f"{0 if arrays_eval.numbers is None else arrays_eval.numbers.shape[1]} numbers + "
        f"{0 if tab_prep is None else len(tab_prep.categorical)} categories")
    if "rotation" in spec.modalities:
        if seq_prep is None:
            seq_prep = fit_sequences(cfg, train)
            release_memory()
        for arrays, keys, window in windows:
            arrays.seq_numbers, arrays.seq_codes, arrays.seq_len = sequence_arrays(
                cfg, seq_prep, keys, window)
            release_memory()
        if arrays_train is not None:
            counts["rotation_present_train"] = float((arrays_train.seq_len > 0).mean())
            log(f"rotation: {counts['rotation_present_train']:.1%} of training flights have "
                "earlier legs")
    tables = {}
    if spec.slots:
        maps = {}
        for table in sorted({t for _, t, _ in spec.slots}):
            keys_arrow, rows_of_unit, tensor = table_to_device(cfg, table, dev)
            tables[table] = tensor
            maps[table] = (keys_arrow, rows_of_unit)
            log(f"embedding table {table}: {tensor.shape[0]:,} x {tensor.shape[1]} on {dev}")
            release_memory()
        indexes = flight_slot_rows(cfg, [keys for _, keys, _ in windows], spec.slots, maps)
        for (arrays, _, _), index in zip(windows, indexes, strict=True):
            arrays.slot_index, arrays.slot_table = index, [t for _, t, _ in spec.slots]
        del maps
        release_memory()
        if arrays_train is not None:
            for j, (slot, _, _) in enumerate(spec.slots):
                counts[f"{slot}_present_train"] = float(
                    (arrays_train.slot_index[:, j] >= 0).mean())
    return Prepared(arrays_train, arrays_eval, preds, tables, tab_prep, seq_prep, features,
                    constant, constants, counts)


def build_net(arch: str, spec: FusionSpec, prep: Prepared, hp: dict) -> FusionNet:
    seq = prep.seq_prep
    sequence = (neural.RotationEncoder(len(seq.numeric_names), seq.n_statuses, seq.n_airports,
                                       hidden=GRU_HIDDEN) if seq is not None else None)
    c = prep.constants
    numbers = prep.evaluate.numbers                   # same columns as the training arrays
    hidden = ({block: hidden_encoding(prep.tab_prep, block) for block in BLOCKS}
              if prep.tab_prep is not None else {})
    return FusionNet(
        arch, spec, [int(prep.tables[t].shape[1]) for _, t, _ in spec.slots],
        n_numbers=0 if numbers is None else numbers.shape[1],
        cardinalities=prep.tab_prep.cardinalities if prep.tab_prep else (), sequence=sequence,
        median=c["median_delay_min"], late_rate=c["late_rate"],
        next_median=c["next_median_delay_min"], token_dim=hp["token_dim"],
        tabular_hidden=tuple(hp["tabular_hidden"]), hidden=tuple(hp["hidden"]),
        dropout=hp["dropout"], modality_dropout=hp["modality_dropout"], heads=hp["heads"],
        layers=hp["layers"], hidden_tabular=hidden)


# ---- metrics of a finished model ----------------------------------------------------------------

def next_leg_scores(preds: pd.DataFrame, next_median: float) -> dict:
    """Propagation on the next_label_ok rows: MAE of the next-leg head, on the late next legs,
    ROC-AUC of its minutes, and the MAE of the training median for reference."""
    part = preds[preds["next_label_ok"].astype(bool)]
    y, y15 = part["y_next_dep_delay"], part["y_next_dep_del15"]
    return {"rows": len(part), "mae": metrics.mae(y, part["pred_next_delay"]),
            "mae_late": metrics.mae(y, part["pred_next_delay"], y15.eq(1)),
            "roc_auc": metrics.roc_auc(y15, part["pred_next_delay"]),
            "constant_mae": metrics.mae(y, np.full(len(y), next_median))}


def gate_summary(net: FusionNet, out: dict) -> dict | None:
    """Average gate weight per modality over all flights and over the flights where the
    modality is present (gated fusion only)."""
    if "weights" not in out:
        return None
    w, here = out["weights"], out["here"]
    names = net.gate_modalities
    return {"mean": {m: float(w[:, j].mean()) for j, m in enumerate(names)},
            "mean_when_present": {m: float(w[here[:, j] > 0, j].mean()) if (here[:, j] > 0).any()
                                  else None for j, m in enumerate(names)},
            "present_share": {m: float((here[:, j] > 0).mean()) for j, m in enumerate(names)}}


# ---- one run ------------------------------------------------------------------------------------

def default_windows(cfg: dict) -> tuple[tuple[str, str], tuple[str, str]]:
    train_months = data.split_months(cfg, "train")
    eval_months = data.split_months(cfg, "validation")
    return (train_months[0], train_months[-1]), (eval_months[0], eval_months[-1])


def train_fusion(cfg: dict, *, arch: str, seed: int = DECISION_SEED,
                 spec: FusionSpec | None = None, run_name: str | None = None,
                 experiment: str = EXPERIMENT, train: tuple[str, str] | None = None,
                 evaluate: tuple[str, str] | None = None, force: bool = False,
                 params: dict | None = None, rule_path=None) -> dict:
    """Train one fusion model on the training months, early-stopped and scored on validation;
    log it to MLflow and save it under <results_dir>/<run_name>/. Returns metrics.json."""
    spec = spec or FusionSpec()
    if arch not in ARCHITECTURES:
        raise ValueError(f"unknown architecture {arch!r}: one of {ARCHITECTURES}")
    rule = report.decision_rule(rule_path or report.LEARNING_LOG,
                                topic=report.FUSION_RULE_TOPIC)
    default_train, default_eval = default_windows(cfg)
    train, evaluate = train or default_train, evaluate or default_eval
    if not check_windows(cfg, train, evaluate):          # time split + test lock first
        raise ValueError("a fusion run is scored on the validation split only (early stopping "
                         "and every choice of Phase 4 are made there)")
    run_name = run_name or default_run_name(arch, spec, seed)
    final_dir = run_dir(cfg, run_name)
    if final_dir.exists() and not force:
        raise FileExistsError(f"{final_dir} exists: choose another --run-name or pass --force")
    hp = {**DEFAULTS, **(params or {})}
    checked = {name: encoder_check(cfg, name, RADAR_ENCODER if name == "radar" else None,
                                   evaluate, True)
               for name in ("text", "radar") if name in spec.modalities}
    gold = data.gold_version(cfg)
    work = final_dir.with_name(run_name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    dev = neural.device()
    mlflow = mlflow_setup(cfg, experiment)
    with Timer() as total, PeakMemory() as memory:
        say(f"run {run_name}: {arch} fusion, {spec.label()}, seed {seed}; train {train[0]} -> "
            f"{train[1]}, evaluate {evaluate[0]} -> {evaluate[1]} on {dev} | Gold "
            f"{gold['gold_sha256']}")
        with Timer() as t_prep:
            prep = prepare(cfg, spec, train, evaluate, dev)
        torch.manual_seed(seed)                     # the first weights depend on the seed too
        net = build_net(arch, spec, prep, hp)
        n_params = sum(p.numel() for p in net.parameters())
        tables = neural.Tables(prep.tables, dev) if prep.tables else None
        scales = {"mae": prep.constants["mae_scale"], "next_mae": prep.constants["next_mae_scale"]}
        say(f"data ready in {t_prep.seconds:.0f} s; network {n_params:,} parameters; slots "
            f"{[s for s, _, _ in spec.slots]}")
        preds = prep.preds
        with mlflow.start_run(run_name=run_name) as run:
            run_id = run.info.run_id
            mlflow.set_tags({"phase": "4", "arch": arch, "modalities": "+".join(spec.modalities),
                             "no_destination": str(spec.no_destination),
                             "drop_sources": "+".join(spec.drop_sources), "seed": str(seed),
                             "version": str(VERSION)})
            mlflow.log_params(_mlflow_params({
                "arch": arch, "modalities": "+".join(spec.modalities),
                "no_destination": spec.no_destination,
                "drop_sources": "+".join(spec.drop_sources), "seed": seed, "train_start": train[0],
                "train_end": train[1], "eval_start": evaluate[0], "eval_end": evaluate[1],
                "train_rows": len(prep.train), "eval_rows": len(prep.evaluate),
                "device": str(dev), "text_form": TEXT_FORM if "text" in spec.modalities else "",
                "radar_encoder": RADAR_ENCODER if "radar" in spec.modalities else "",
                "n_inputs": len(prep.features), "n_params": n_params, **hp, **gold}))
            mlflow.log_text(rule, "fusion_rule.md")
            fitted = neural.fit(
                net, prep.train, prep.evaluate, tables, dev, mae_scale=scales["mae"],
                lr=hp["lr"], batch_size=hp["batch_size"], weight_decay=hp["weight_decay"],
                max_epochs=hp["max_epochs"], patience=hp["patience"], log=say, seed=seed,
                loss_fn=lambda model, b: fusion_loss(model, b, scales),
                score_fn=lambda model: fusion_scores(model, prep.evaluate, tables, dev, scales))
            for row in fitted.history:
                mlflow.log_metrics(_finite({k: v for k, v in row.items() if k != "epoch"}),
                                   step=row["epoch"])
            out = predict(fitted.net, prep.evaluate, tables, dev)
            preds["pred_delay"], preds["pred_late15"] = out["minutes"], out["prob"]
            preds["pred_next_delay"] = out["next"]
            results = {
                "model": score_metrics(preds, "pred_delay", "pred_late15", True, cfg, True),
                "groups": group_metrics(preds, "pred_delay", "pred_late15"),
                "reliability": metrics.reliability_table(preds["y_dep_del15"],
                                                         preds["pred_late15"]),
                "next_leg": next_leg_scores(preds, prep.constants["next_median_delay_min"]),
                "gate_weights": gate_summary(fitted.net, out)}
            m, nl = results["model"], results["next_leg"]
            mlflow.log_metrics(_finite({**{k: m.get(k) for k in (
                "mae", "mae_late", "mae_storm", "roc_auc", "pr_auc", "ece", "f1",
                "cost_per_1000")}, "next_mae": nl["mae"]}))
            settings = {"arch": arch, "modalities": list(spec.modalities),
                        "no_destination": spec.no_destination,
                        "drop_sources": list(spec.drop_sources), "seed": seed,
                        "version": VERSION, "params": hp,
                        "best_epoch": fitted.best_epoch, "epochs": fitted.epochs,
                        "history": fitted.history, "constants": prep.constants,
                        "n_params": n_params}
            inputs = {"features": prep.features, "dropped_constant": prep.constant,
                      "prep": prep.tab_prep.to_dict() if prep.tab_prep else None,
                      "nan_means_none": prep.tab_prep.reported if prep.tab_prep else [],
                      "slots": [{"slot": s, "table": t, "modality": mo}
                                for s, t, mo in spec.slots],
                      "text_form": TEXT_FORM if "text" in spec.modalities else None,
                      "text_encoder": embed.TEXT_ENCODER if "text" in spec.modalities else None,
                      "radar_encoder": RADAR_ENCODER if "radar" in spec.modalities else None,
                      "present_share_train": prep.counts,
                      "modality_dropout": {
                          "p": hp["modality_dropout"], "blocks": BLOCK_PREFIXES,
                          "active": dict(zip(BLOCKS, fitted.net.active, strict=True)),
                          "hidden_tabular_inputs": hidden_input_names(prep.tab_prep)},
                      "sequence": None if prep.seq_prep is None else {
                          "prep": prep.seq_prep.to_dict(),
                          "numbers": prep.seq_prep.numeric_names, "gru_hidden": GRU_HIDDEN,
                          "legs_file": str(rotation.legs_file(cfg))}}
            report_json = {
                "run": {"name": run_name, "experiment": experiment, "mlflow_run_id": run_id,
                        "arch": arch, "modalities": list(spec.modalities),
                        "no_destination": spec.no_destination,
                        "drop_sources": list(spec.drop_sources), "seed": seed,
                        "train": list(train), "evaluate": list(evaluate), "on_validation": True,
                        "device": str(dev), "created": str(pd.Timestamp.now().floor("s"))},
                "gold": gold,
                "rows": {"train": len(prep.train), "evaluate": len(prep.evaluate),
                         "evaluate_days": int(preds["id_date"].nunique())},
                "encoder_check": checked, "present_share_train": prep.counts, **results,
                "training": {"best_epoch": fitted.best_epoch, "epochs": fitted.epochs,
                             "train_seconds": fitted.seconds,
                             "prepare_seconds": t_prep.seconds}}
            preds.to_parquet(work / "predictions.parquet", index=False)
            torch.save(fitted.net.state_dict(), work / "model.pt")
            (work / "settings.json").write_text(json.dumps(to_json(settings), indent=2),
                                                encoding="utf-8")
            (work / "inputs.json").write_text(json.dumps(to_json(inputs), indent=2),
                                              encoding="utf-8")
            mlflow.log_artifact(str(work / "settings.json"))
    report_json["timing"] = {"total_seconds": total.seconds, "train_seconds": fitted.seconds,
                             "prepare_seconds": t_prep.seconds}
    report_json["memory"] = {"peak_gb": memory.gb, "process_peak_gb": process_peak_gb(),
                             "gpu_peak_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)
                             if dev.type == "cuda" else None}
    (work / "metrics.json").write_text(json.dumps(to_json(report_json), indent=2),
                                       encoding="utf-8")
    if final_dir.exists():
        shutil.rmtree(final_dir)
    work.rename(final_dir)
    with mlflow.start_run(run_id=run_id):
        mlflow.log_metrics({"total_seconds": total.seconds, "peak_memory_gb": memory.gb})
        mlflow.log_artifact(str(final_dir / "metrics.json"))
        mlflow.set_tag("results_dir", str(final_dir))
    m = report_json["model"]
    say(f"run {run_name} done in {total.seconds:.0f} s (best epoch {fitted.best_epoch} of "
        f"{fitted.epochs}), peak {memory.gb} GB: MAE {m['mae']:.2f} min, ROC-AUC "
        f"{m['roc_auc']:.4f}, next-leg MAE {report_json['next_leg']['mae']:.2f} -> {final_dir}")
    return report_json


# ---- outage check: a saved model with a whole source hidden on every flight ---------------------

def outage_metrics(preds: pd.DataFrame, minutes: str, prob: str, nxt: str, cfg: dict) -> dict:
    """MAE, ROC-AUC, PR-AUC, storm-day MAE and next-leg MAE of one set of predictions."""
    m = score_metrics(preds, minutes, prob, True, cfg, False)
    part = preds[preds["next_label_ok"].astype(bool)]
    return {"mae": m["mae"], "mae_late": m["mae_late"], "mae_storm": m["mae_storm"],
            "roc_auc": m["roc_auc"], "pr_auc": m["pr_auc"], "ece": m["ece"],
            "next_mae": metrics.mae(part["y_next_dep_delay"], part[nxt])}


def score_hidden(cfg: dict, run_name: str, blocks=("radar",), *, experiment: str = EXPERIMENT,
                 force: bool = False) -> dict:
    """Score a saved fusion model on its validation flights twice: as trained, and with the
    sources `blocks` hidden on every flight (slots masked + tabular inputs at their Gold missing
    values, encoded by the run's own fitted TabularPrep). Nothing is retrained and only the
    validation rows are read; the normal scores must reproduce the saved predictions. Writes
    <results_dir>/<run>_outage_<blocks>/ (metrics.json, predictions.parquet) + one MLflow run."""
    blocks = tuple(b for b in BLOCKS if b in blocks)
    if not blocks:
        raise ValueError(f"blocks must name at least one of {BLOCKS}")
    folder = run_dir(cfg, run_name)
    def read(file: str) -> dict:
        return json.loads((folder / file).read_text(encoding="utf-8"))

    settings, inputs, saved = read("settings.json"), read("inputs.json"), read("metrics.json")
    train, evaluate = tuple(saved["run"]["train"]), tuple(saved["run"]["evaluate"])
    if not check_windows(cfg, train, evaluate):          # time split + test lock first
        raise ValueError("the outage check scores validation runs only")
    name = f"{run_name}_outage_{'+'.join(blocks)}"
    out_dir = run_dir(cfg, name)
    if out_dir.exists() and not force:
        raise FileExistsError(f"{out_dir} exists: pass --force")
    spec = spec_of(settings)
    fitted = {"tab_prep": TabularPrep.from_dict(inputs["prep"]) if inputs["prep"] else None,
              "seq_prep": rotation.SequencePrep(**inputs["sequence"]["prep"])
              if inputs["sequence"] else None,
              "constants": settings["constants"], "features": inputs["features"],
              "constant": inputs["dropped_constant"]}
    dev = neural.device()
    mlflow = mlflow_setup(cfg, experiment)
    with Timer() as total:
        prep = prepare(cfg, spec, train, evaluate, dev, fitted=fitted)
        net = build_net(settings["arch"], spec, prep, settings["params"])
        net.load_state_dict(torch.load(folder / "model.pt", map_location="cpu"))
        net.to(dev)
        tables = neural.Tables(prep.tables, dev) if prep.tables else None
        preds = prep.preds
        normal = predict(net, prep.evaluate, tables, dev)
        net.force_hide = set(blocks)
        hidden = predict(net, prep.evaluate, tables, dev)
        net.force_hide = set()
        stored = pd.read_parquet(folder / "predictions.parquet",
                                 columns=["id_flight_key", "pred_delay", "pred_late15"])
        if not (stored["id_flight_key"].to_numpy() == preds["id_flight_key"].to_numpy()).all():
            raise ValueError("the validation flights differ from the saved predictions")
        reproduced = {"max_abs_diff_minutes": float(np.abs(
                          stored["pred_delay"].to_numpy() - normal["minutes"]).max()),
                      "max_abs_diff_prob": float(np.abs(
                          stored["pred_late15"].to_numpy() - normal["prob"]).max())}
        for tag, out in (("normal", normal), ("hidden", hidden)):
            preds[f"pred_delay_{tag}"], preds[f"pred_late15_{tag}"] = out["minutes"], out["prob"]
            preds[f"pred_next_delay_{tag}"] = out["next"]
        scores = {tag: outage_metrics(preds, f"pred_delay_{tag}", f"pred_late15_{tag}",
                                      f"pred_next_delay_{tag}", cfg)
                  for tag in ("normal", "hidden")}
    result = {"run": {"name": name, "source_run": run_name, "hidden": list(blocks),
                      "evaluate": list(evaluate), "device": str(dev),
                      "created": str(pd.Timestamp.now().floor("s"))},
              "rows": len(preds), "reproduced": reproduced, **scores,
              "difference": {k: scores["hidden"][k] - scores["normal"][k]
                             for k in scores["normal"]},
              "hidden_tabular_inputs": {b: hidden_input_names(prep.tab_prep).get(b, [])
                                        for b in blocks},
              "seconds": total.seconds}
    work = out_dir.with_name(name + ".part")
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    preds.to_parquet(work / "predictions.parquet", index=False)
    (work / "metrics.json").write_text(json.dumps(to_json(result), indent=2), encoding="utf-8")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    work.rename(out_dir)
    with mlflow.start_run(run_name=name):
        mlflow.set_tags({"phase": "4", "kind": "outage_check", "source_run": run_name,
                         "hidden": "+".join(blocks)})
        mlflow.log_params({"source_run": run_name, "hidden": "+".join(blocks),
                           "eval_start": evaluate[0], "eval_end": evaluate[1]})
        mlflow.log_metrics(_finite({f"{tag}_{k}": v for tag in ("normal", "hidden")
                                    for k, v in scores[tag].items()}))
        mlflow.log_artifact(str(out_dir / "metrics.json"))
    say(f"{name}: MAE {scores['normal']['mae']:.3f} -> {scores['hidden']['mae']:.3f}, ROC-AUC "
        f"{scores['normal']['roc_auc']:.4f} -> {scores['hidden']['roc_auc']:.4f} (saved "
        f"predictions reproduced to {reproduced['max_abs_diff_minutes']:.2e} min) -> {out_dir}")
    return result


# ---- command line -------------------------------------------------------------------------------

def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train and evaluate one Phase 4 fusion model "
                                            "(train 2024-2025, validation 2026-01 -> 02), or "
                                            "score a saved one with a source hidden.")
    p.add_argument("--arch", choices=ARCHITECTURES)
    p.add_argument("--seed", type=int, default=DECISION_SEED)
    p.add_argument("--modalities", nargs="+", choices=MODALITIES, default=list(MODALITIES))
    p.add_argument("--no-destination", action="store_true",
                   help="remove the destination weather (x_d_ inputs, destination slots)")
    p.add_argument("--drop-source", nargs="+", choices=BLOCKS, default=[],
                   help="remove a whole source: its slots AND its tabular inputs (radar: "
                        "x_*_radar_*; text: every METAR and TAF input)")
    p.add_argument("--run-name")
    p.add_argument("--outage-of", metavar="RUN",
                   help="score the saved run RUN on validation with --hide sources hidden")
    p.add_argument("--hide", nargs="+", choices=BLOCKS, default=["radar"])
    p.add_argument("--experiment", default=EXPERIMENT)
    p.add_argument("--force", action="store_true")
    args = p.parse_args(argv)
    if (args.arch is None) == (args.outage_of is None):
        p.error("give either --arch (train a model) or --outage-of RUN (score a saved one)")
    return args


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()
    if args.outage_of:
        score_hidden(cfg, args.outage_of, args.hide, experiment=args.experiment,
                     force=args.force)
        return
    spec = FusionSpec(tuple(args.modalities), args.no_destination, tuple(args.drop_source))
    train_fusion(cfg, arch=args.arch, seed=args.seed, spec=spec, run_name=args.run_name,
                 experiment=args.experiment, force=args.force)


if __name__ == "__main__":
    main()
