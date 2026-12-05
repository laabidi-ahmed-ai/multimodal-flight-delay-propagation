"""The Phase 3 networks and their training loop (docs/project_plan.md section 10, Phase 3).

One network shape for every unimodal model, so the models differ only by their inputs:

    numbers (scaled inputs + 0/1 flags)  --+
    category embeddings (0 = unseen)     --+--> MLP --> embedding (EMB_DIM) --+--> minutes
    slots: frozen embeddings (text,      --+                                  +--> P(late >= 15)
           radar) x present (0/1) + flag

- tabular MLP: numbers + categories (all 82 inputs);
- text: 4 slots (origin METAR, origin TAF, destination METAR, destination TAF);
- radar: 2 slots (origin, destination), the same frozen encoder for both;
- references: numbers only (the parsed weather / radar / rotation x_ columns);
- rotation (step 3.4): one sequence slot, RotationEncoder = a small GRU over the aircraft's
  earlier legs in its current chain, trained with the head (not frozen).
A missing slot (no TAF station, too old, no report, a radar frame not ok) is MASKED: its
vector is multiplied by 0 and its 'present' flag is 0. It is never embedded as an empty text
or an empty image.

Training: minutes head = L1 loss (its best constant is the median, like XGBoost's
reg:absoluteerror, so the MAE is comparable), late head = binary cross-entropy. Loss = L1 /
(training MAE of the median) + BCE, so both parts start near 1. AdamW, the learning rate is cut
by 3 when the validation loss stops improving, and training stops when it has not improved for
PATIENCE epochs: the weights of the best validation epoch are kept (early stopping on
validation only). With fixed_epochs (an evaluation window that is not validation: the summer
backtest) exactly that many epochs are trained and nothing is chosen on that window.
"""
from __future__ import annotations

import copy
import math
import time
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn

from src.models import metrics

SEED = 2026
EMB_DIM = 128
PATIENCE = 3
MAX_EPOCHS = 30


def device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def embedding_dim(cardinality: int) -> int:
    """Width of a category embedding: grows slowly with the number of levels, at most 16."""
    return int(min(16, max(2, round(1.6 * cardinality ** 0.56))))


# ---- the data of one split ----------------------------------------------------------------------

@dataclass
class Arrays:
    """Everything a network reads for a set of flights (numpy, kept on the CPU).
    slot_index[:, s] = row of slot s in tables[slot_table[s]], -1 = masked."""
    y_delay: np.ndarray
    y_late: np.ndarray
    numbers: np.ndarray | None = None          # (n, n_numbers) float32
    codes: np.ndarray | None = None            # (n, n_categories) any integer type
    slot_index: np.ndarray | None = None       # (n, n_slots) any integer type, -1 = masked
    slot_table: list[str] = field(default_factory=list)
    # rotation GRU (src/models/rotation.py SequencePrep): earlier legs, oldest first
    seq_numbers: np.ndarray | None = None      # (n, max_legs, n_leg_numbers) float32
    seq_codes: np.ndarray | None = None        # (n, max_legs, 3) int16: status, origin, dest
    seq_len: np.ndarray | None = None          # (n,) int8, 0 = no earlier leg (masked slot)
    # next-leg label of the fusion (src/models/fusion.py): 0 where next_ok is 0, never NaN
    y_next: np.ndarray | None = None           # (n,) float32
    next_ok: np.ndarray | None = None          # (n,) float32, 1 = next_label_ok

    def __len__(self) -> int:
        return len(self.y_delay)


class Tables:
    """The frozen embedding tables (one per unit type), as torch tensors on the device."""

    def __init__(self, tables: dict[str, np.ndarray], dev: torch.device):
        self.tensors = {name: torch.as_tensor(t).to(dev) for name, t in tables.items()}

    def dim(self, name: str) -> int:
        return int(self.tensors[name].shape[1])


def batch(arrays: Arrays, idx: np.ndarray, tables: Tables | None,
          dev: torch.device) -> dict[str, torch.Tensor]:
    """Tensors of the rows idx. A masked slot gives a zero vector and present = 0."""
    out: dict[str, torch.Tensor] = {
        "y_delay": torch.as_tensor(arrays.y_delay[idx], device=dev),
        "y_late": torch.as_tensor(arrays.y_late[idx], device=dev)}
    if arrays.numbers is not None:
        out["numbers"] = torch.as_tensor(arrays.numbers[idx], device=dev)
    if arrays.codes is not None:
        out["codes"] = torch.as_tensor(arrays.codes[idx], device=dev).long()
    if arrays.y_next is not None:
        out["y_next"] = torch.as_tensor(arrays.y_next[idx], device=dev)
        out["next_ok"] = torch.as_tensor(arrays.next_ok[idx], device=dev)
    if arrays.slot_index is not None:
        slots, present = [], []
        index = torch.as_tensor(arrays.slot_index[idx], device=dev).long()
        for s, name in enumerate(arrays.slot_table):
            here = index[:, s] >= 0
            rows = tables.tensors[name][index[:, s].clamp(min=0)].float()
            slots.append(rows * here.unsqueeze(1))
            present.append(here.float())
        out["slots"] = slots
        out["present"] = torch.stack(present, dim=1)
    if arrays.seq_len is not None:
        out["seq_numbers"] = torch.as_tensor(arrays.seq_numbers[idx], device=dev)
        out["seq_codes"] = torch.as_tensor(arrays.seq_codes[idx].astype(np.int64), device=dev)
        out["seq_len"] = torch.as_tensor(arrays.seq_len[idx].astype(np.int64), device=dev)
    return out


# ---- the network --------------------------------------------------------------------------------

class RotationEncoder(nn.Module):
    """The aircraft's earlier legs (oldest -> newest) -> one vector (Phase 3 step 3.4).

    Per leg: the scaled numbers + their 0/1 "known" flags, a status embedding and the origin /
    destination embeddings (ONE airport table for both; code 0 = padding or a level never seen
    in training = a zero vector). A GRU reads the legs of each flight in order (packed: the
    padding after the newest leg is never read); its state after the newest leg is the output.
    A flight without earlier legs is a masked slot: zero vector, present = 0."""

    def __init__(self, n_numbers: int, n_statuses: int, n_airports: int, hidden: int = 64,
                 status_dim: int = 4, airport_dim: int = 8):
        super().__init__()
        self.status = nn.Embedding(n_statuses, status_dim, padding_idx=0)
        self.airport = nn.Embedding(n_airports, airport_dim, padding_idx=0)
        self.gru = nn.GRU(n_numbers + status_dim + 2 * airport_dim, hidden, batch_first=True)
        self.out_dim = hidden

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        lengths = b["seq_len"]
        here = lengths > 0
        out = torch.zeros(len(lengths), self.out_dim, device=lengths.device)
        if here.any():
            codes = b["seq_codes"][here]
            x = torch.cat([b["seq_numbers"][here], self.status(codes[..., 0]),
                           self.airport(codes[..., 1]), self.airport(codes[..., 2])], dim=-1)
            packed = nn.utils.rnn.pack_padded_sequence(x, lengths[here].cpu(), batch_first=True,
                                                       enforce_sorted=False)
            _, last = self.gru(packed)
            out[here] = last[-1]
        return out, here.float()


class UnimodalNet(nn.Module):
    """numbers + category embeddings + masked slots (+ an optional sequence encoder, the
    rotation GRU) -> MLP -> embedding -> two heads."""

    def __init__(self, n_numbers: int = 0, cardinalities=(), slot_dims=(),
                 hidden=(512, 256), dropout: float = 0.1, median: float = 0.0,
                 late_rate: float = 0.2, sequence: nn.Module | None = None):
        super().__init__()
        self.embeddings = nn.ModuleList(
            nn.Embedding(card, embedding_dim(card), padding_idx=0) for card in cardinalities)
        self.slot_norms = nn.ModuleList(nn.LayerNorm(d) for d in slot_dims)
        # the sequence slot is masked like the others (LayerNorm, x present, + the flag)
        self.sequence = sequence
        self.sequence_norm = nn.LayerNorm(sequence.out_dim) if sequence is not None else None
        width = (n_numbers + sum(e.embedding_dim for e in self.embeddings)
                 + sum(slot_dims) + len(slot_dims)
                 + (sequence.out_dim + 1 if sequence is not None else 0))
        if width == 0:
            raise ValueError("a network needs at least one input")
        layers, previous = [], width
        for size in (*hidden, EMB_DIM):
            layers += [nn.Linear(previous, size), nn.ReLU(), nn.Dropout(dropout)]
            previous = size
        self.trunk = nn.Sequential(*layers[:-1])          # no dropout on the embedding itself
        self.minutes = nn.Linear(EMB_DIM, 1)
        self.late = nn.Linear(EMB_DIM, 1)
        with torch.no_grad():       # start from the constant model: median, training late rate
            self.minutes.bias.fill_(median)
            self.late.bias.fill_(math.log(late_rate / (1 - late_rate)))

    def embed(self, b: dict[str, torch.Tensor]) -> torch.Tensor:
        parts = []
        if "numbers" in b:
            parts.append(b["numbers"])
        for j, table in enumerate(self.embeddings):
            parts.append(table(b["codes"][:, j]))
        if "slots" in b:
            for s, norm in enumerate(self.slot_norms):
                parts.append(norm(b["slots"][s]) * b["present"][:, s:s + 1])
            parts.append(b["present"])
        if self.sequence is not None:
            vector, present = self.sequence(b)
            parts += [self.sequence_norm(vector) * present.unsqueeze(1), present.unsqueeze(1)]
        return self.trunk(torch.cat(parts, dim=1))

    def forward(self, b: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        emb = self.embed(b)
        return self.minutes(emb).squeeze(1), self.late(emb).squeeze(1)


# ---- training -----------------------------------------------------------------------------------

@dataclass
class Fitted:
    net: UnimodalNet
    epochs: int                       # epochs trained
    best_epoch: int                   # epoch whose weights are kept (1-based)
    history: list[dict]
    seconds: float


def loss_parts(net: UnimodalNet, b: dict, mae_scale: float) -> torch.Tensor:
    minutes, logit = net(b)
    l1 = (minutes - b["y_delay"]).abs().mean() / mae_scale
    bce = nn.functional.binary_cross_entropy_with_logits(logit, b["y_late"])
    return l1 + bce


@torch.no_grad()
def predict(net: UnimodalNet, arrays: Arrays, tables: Tables | None, dev: torch.device,
            batch_size: int = 16384, embeddings: bool = False):
    """(minutes, probability) for every row, in order; with embeddings=True also the
    (n, EMB_DIM) embedding of every row (float32)."""
    net.eval()
    minutes, probs, embs = [], [], []
    for start in range(0, len(arrays), batch_size):
        idx = np.arange(start, min(start + batch_size, len(arrays)))
        b = batch(arrays, idx, tables, dev)
        emb = net.embed(b)
        minutes.append(net.minutes(emb).squeeze(1).cpu().numpy())
        probs.append(torch.sigmoid(net.late(emb).squeeze(1)).cpu().numpy())
        if embeddings:
            embs.append(emb.cpu().numpy())
    out = (np.concatenate(minutes), np.concatenate(probs))
    return (*out, np.concatenate(embs)) if embeddings else out


def validation_loss(net, arrays, tables, dev, mae_scale) -> dict:
    minutes, prob = predict(net, arrays, tables, dev)
    y, y15 = arrays.y_delay, arrays.y_late
    p = np.clip(prob, 1e-7, 1 - 1e-7)
    bce = float(-np.mean(y15 * np.log(p) + (1 - y15) * np.log(1 - p)))
    mae = metrics.mae(y, minutes)
    return {"loss": mae / mae_scale + bce, "mae": mae, "roc_auc": metrics.roc_auc(y15, prob),
            "bce": bce}


def fit(net: nn.Module, train: Arrays, valid: Arrays, tables: Tables | None,
        dev: torch.device, *, mae_scale: float, lr: float = 1e-3, batch_size: int = 4096,
        weight_decay: float = 1e-4, max_epochs: int = MAX_EPOCHS, patience: int = PATIENCE,
        fixed_epochs: int | None = None, log=print, seed: int = SEED, loss_fn=None,
        score_fn=None) -> Fitted:
    """Train with early stopping on `valid` (or exactly fixed_epochs epochs when the
    evaluation rows are not the validation split: then `valid` is only reported, the LAST
    epoch is kept and nothing is chosen on it).

    loss_fn(net, batch) -> training loss and score_fn(net) -> {'loss', 'mae', 'roc_auc', ...}
    on `valid` default to the two-head loss of the unimodal networks; the fusion passes its
    own (three heads). `seed` fixes the shuffling and every random draw of the training."""
    loss_fn = loss_fn or (lambda model, b: loss_parts(model, b, mae_scale))
    score_fn = score_fn or (lambda model: validation_loss(model, valid, tables, dev, mae_scale))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    net.to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=weight_decay)
    plateau = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=1 / 3, patience=0)
    best, best_state, best_epoch, waited, history = math.inf, None, 0, 0, []
    started = time.perf_counter()
    epochs = fixed_epochs or max_epochs
    for epoch in range(1, epochs + 1):
        net.train()
        order = rng.permutation(len(train))
        total, n_batches, t0 = torch.zeros((), device=dev), 0, time.perf_counter()
        for start in range(0, len(order), batch_size):
            b = batch(train, order[start:start + batch_size], tables, dev)
            loss = loss_fn(net, b)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, n_batches = total + loss.detach(), n_batches + 1   # summed on the device
        scores = score_fn(net)
        row = {"epoch": epoch, "train_loss": float(total) / n_batches, "seconds":
               time.perf_counter() - t0, "lr": opt.param_groups[0]["lr"],
               **{f"valid_{k}": v for k, v in scores.items()}}
        history.append(row)
        extra = f", next-leg MAE {scores['next_mae']:.2f}" if "next_mae" in scores else ""
        log(f"epoch {epoch}: train loss {row['train_loss']:.4f} | valid loss "
            f"{scores['loss']:.4f}, MAE {scores['mae']:.2f}, ROC-AUC {scores['roc_auc']:.4f}"
            f"{extra} ({row['seconds']:.0f} s)")
        if fixed_epochs:
            continue
        plateau.step(scores["loss"])
        if scores["loss"] < best - 1e-4:
            best, best_epoch, waited = scores["loss"], epoch, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            waited += 1
            if waited >= patience:
                break
    if best_state is not None:
        net.load_state_dict(best_state)
    else:
        best_epoch = len(history)
    return Fitted(net, len(history), best_epoch, history, time.perf_counter() - started)
