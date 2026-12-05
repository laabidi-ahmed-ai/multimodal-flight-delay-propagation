"""The small radar CNN trained from scratch: the reference image candidate (Phase 3, step 3.3).

Why a scratch CNN next to ResNet18: radar maps are not photos, so ImageNet pretraining may help
less than expected. The CNN is trained on a sample of flights, then frozen; from there it is
treated exactly like ResNet18: every radar unit is embedded once (src/models/embed.py) and the
same head is trained on all flights (src/models/train_unimodal.py), so both candidates are
compared on the same flights with the same head.

Training: one CNN shared by origin and destination, its two outputs + 'present' flags -> the
Phase 3 head (src/models/neural.py). A masked side (frames not all ok) is not run through the
CNN: zero vector, present = 0. The sample triples are stored once as uint8 (dBZ in 0.5 steps)
in <phase3_dir>/cache/radar/<sample>/.

Two variants (VARIANTS), each with its own sample, encoder file and embedding cache:
- small_cnn: training flights of all training months + validation flights; early stopping on
  the validation flights. Used for the validation runs.
- small_cnn_summer: the encoder of the summer runs (evaluated on 2025-06 -> 08, inside the
  training period). Same size and seed, but trained only on flights of 2024-01 -> 2025-05, for
  exactly the best number of epochs of small_cnn, so nothing is chosen on the summer window.
  small_cnn cannot be used there: part of its training flights are in the summer window.
encoder_training_flights() lists the flights an encoder learned from; train_unimodal refuses a
run whose evaluation window contains one of them (check_encoder_window).

Commands:
    python -m src.models.radar_cnn sample [--variant small_cnn_summer]   (no label)
    python -m src.models.radar_cnn train  [--variant small_cnn_summer]   (needs the rule)
"""
from __future__ import annotations

import copy
import json
import math
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.features import radar_image
from src.models import data, embed, metrics, neural, units
from src.transform.silver_io import months_between

EMB = 128
SAMPLE_FLIGHTS = {"train": 100_000, "validation": 20_000}
SEED = 2026
MAIN = "small_cnn"
# variant -> last training month of its sample (None = every training month) and the variant
# whose best epoch it reuses (None = early stopping on the validation sample)
VARIANTS = {
    "small_cnn": {"train_end": None, "epochs_from": None},
    "small_cnn_summer": {"train_end": "2025-05", "epochs_from": "small_cnn"},
}


class SmallRadarCNN(nn.Module):
    """3 x 128 x 128 -> 128 numbers: four stride-2 convolution blocks (128 -> 8 px), then the
    mean over the 8 x 8 positions."""

    def __init__(self, emb: int = EMB):
        super().__init__()
        chans = (3, 32, 64, 128, emb)
        blocks = []
        for c_in, c_out in zip(chans[:-1], chans[1:], strict=True):
            blocks += [nn.Conv2d(c_in, c_out, 3, stride=2, padding=1, bias=False),
                       nn.BatchNorm2d(c_out), nn.ReLU()]
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool(self.features(x)).flatten(1)


def check_variant(variant: str) -> str:
    if variant not in VARIANTS:
        raise ValueError(f"unknown small-CNN variant {variant!r}: one of {sorted(VARIANTS)}")
    return variant


def sample_dir(cfg: dict, variant: str = MAIN) -> Path:
    name = "sample" if check_variant(variant) == MAIN else f"sample_{variant}"
    return embed.cache_dir(cfg) / "radar" / name


def encoder_file(cfg: dict, variant: str = MAIN) -> Path:
    return embed.radar_cache_dir(cfg, check_variant(variant)) / "encoder.pt"


def flight_month(keys: pd.Series) -> pd.Series:
    """'YYYY-MM' of each flight from its key (the key starts with FlightDate, and the Gold month
    of a flight is the month of its FlightDate)."""
    return keys.str.slice(0, 7)


# ---- the sample ---------------------------------------------------------------------------------

def pick_flights(flight_units: pd.DataFrame, n_per_split: dict, seed: int = SEED,
                 train_end: str | None = None) -> pd.DataFrame:
    """A fixed random sample of flights with at least one usable radar side, per split.
    train_end ('YYYY-MM'): training flights of later months are never picked."""
    usable = flight_units[flight_units["o_radar"].notna() | flight_units["d_radar"].notna()]
    if train_end is not None:
        late = usable["id_split"].eq("train") & (flight_month(usable["id_flight_key"])
                                                 > train_end)
        usable = usable[~late]
    parts = [usable[usable["id_split"].eq(split)].sample(
        n=min(n, int(usable["id_split"].eq(split).sum())), random_state=seed)
        for split, n in n_per_split.items()]
    return pd.concat(parts).sort_index()


def _read_job(job):
    cfg, day, keys = job
    return keys, embed.read_day_triples(cfg, day, keys)


def write_sample(cfg: dict, variant: str = MAIN, workers: int = 6, log=print) -> dict:
    """Pick the sample flights of a variant and write the uint8 triples of their radar units
    (one memmap, one row per unit) + flights.parquet (flight, split, row of each side, -1 =
    masked)."""
    out = sample_dir(cfg, variant)
    if (out / "done.json").exists():
        return json.loads((out / "done.json").read_text(encoding="utf-8"))
    out.mkdir(parents=True, exist_ok=True)
    train_end = VARIANTS[variant]["train_end"]
    flights = pick_flights(pd.read_parquet(units.units_dir(cfg) / "flight_units.parquet",
                                           columns=["id_flight_key", "id_split", "o_radar",
                                                    "d_radar"]), SAMPLE_FLIGHTS,
                           train_end=train_end)
    keys = pd.Index(sorted(set(flights["o_radar"].dropna()) | set(flights["d_radar"].dropna())))
    for side in "od":
        flights[f"{side}_row"] = keys.get_indexer(flights[f"{side}_radar"].where(
            flights[f"{side}_radar"].notna(), None))
    shape = (len(keys), len(radar_image.LAGS), radar_image.IMAGE_PX, radar_image.IMAGE_PX)
    store = np.lib.format.open_memmap(out / "triples.npy", mode="w+", dtype=np.uint8,
                                      shape=shape)
    day_of = pd.Series(pd.to_datetime([k.rsplit("_", 1)[1][:8] for k in keys]), index=keys)
    jobs = [(cfg, day, list(part.index)) for day, part in day_of.groupby(day_of)]
    started = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, (day_keys, stored) in enumerate(pool.map(_read_job, jobs)):
            store[keys.get_indexer(day_keys)] = stored
            if i % 100 == 0:
                log(f"sample: day {i + 1} / {len(jobs)}")
    store.flush()
    flights.to_parquet(out / "flights.parquet", index=False)
    months = flight_month(flights.loc[flights["id_split"].eq("train"), "id_flight_key"])
    info = {"variant": variant,
            "flights": {s: int(n) for s, n in flights["id_split"].value_counts().items()},
            "train_months": [months.min(), months.max()], "train_end": train_end,
            "units": len(keys), "bytes": int(np.prod(shape)), "seed": SEED,
            "seconds": round(time.perf_counter() - started, 1)}
    (out / "done.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    log(f"sample written: {info}")
    return info


# ---- training -----------------------------------------------------------------------------------

class CnnHead(nn.Module):
    """Shared CNN on both sides + the Phase 3 head (two slots of EMB numbers)."""

    def __init__(self, median: float, late_rate: float):
        super().__init__()
        self.cnn = SmallRadarCNN()
        self.head = neural.UnimodalNet(slot_dims=[EMB, EMB], median=median,
                                       late_rate=late_rate)

    def forward(self, images: list[torch.Tensor], present: torch.Tensor):
        slots = []
        for side, img in enumerate(images):
            vec = torch.zeros(len(present), EMB, device=present.device)
            here = present[:, side] > 0
            if here.any():
                vec[here] = self.cnn(img[here])
            slots.append(vec)
        return self.head({"slots": slots, "present": present})


@dataclass
class SampleData:
    store: np.ndarray            # memmap (units, 3, 128, 128) uint8
    rows: np.ndarray             # (flights, 2) row of origin / destination, -1 = masked
    y_delay: np.ndarray
    y_late: np.ndarray


def _images(sd: SampleData, idx: np.ndarray, scale: dict, dev) -> tuple[list, torch.Tensor]:
    rows = sd.rows[idx]
    present = torch.as_tensor((rows >= 0).astype(np.float32), device=dev)
    images = []
    for side in range(2):
        stored = sd.store[np.clip(rows[:, side], 0, None)]
        frames, _ = radar_image.normalise(radar_image.from_bytes(stored), scale["mean_dbz"],
                                          scale["std_dbz"])
        images.append(torch.as_tensor(frames, device=dev))
    return images, present


def _scores(model, sd, scale, dev, mae_scale, batch_size=512) -> dict:
    model.eval()
    minutes, probs = [], []
    with torch.no_grad():
        for start in range(0, len(sd.y_delay), batch_size):
            idx = np.arange(start, min(start + batch_size, len(sd.y_delay)))
            images, present = _images(sd, idx, scale, dev)
            m, logit = model(images, present)
            minutes.append(m.cpu().numpy())
            probs.append(torch.sigmoid(logit).cpu().numpy())
    m, p = np.concatenate(minutes), np.clip(np.concatenate(probs), 1e-7, 1 - 1e-7)
    bce = float(-np.mean(sd.y_late * np.log(p) + (1 - sd.y_late) * np.log(1 - p)))
    mae = metrics.mae(sd.y_delay, m)
    return {"loss": mae / mae_scale + bce, "mae": mae, "roc_auc": metrics.roc_auc(sd.y_late, p)}


def train_log_file(cfg: dict, variant: str = MAIN) -> Path:
    return encoder_file(cfg, variant).parent / "train_log.json"


def fixed_epochs_of(cfg: dict, variant: str) -> int | None:
    """None (early stopping on the validation sample) or the best epoch of the variant this
    one copies (VARIANTS[...]['epochs_from']), which must be trained first."""
    source = VARIANTS[check_variant(variant)]["epochs_from"]
    if source is None:
        return None
    path = train_log_file(cfg, source)
    if not path.exists():
        raise FileNotFoundError(f"{variant} trains the best number of epochs of {source}: "
                                f"train {source} first (python -m src.models.radar_cnn train)")
    return int(json.loads(path.read_text(encoding="utf-8"))["best_epoch"])


def train_cnn(cfg: dict, variant: str = MAIN, *, lr: float = 1e-3, batch_size: int = 256,
              max_epochs: int = 15, patience: int = neural.PATIENCE, log=print) -> dict:
    """Train the small CNN of a variant on its sample and save its encoder weights. small_cnn:
    early stopping on the validation sample, the best epoch kept. A variant with epochs_from:
    exactly that variant's best number of epochs, the LAST epoch kept, the validation sample
    only reported. Returns the training log."""
    fixed = fixed_epochs_of(cfg, variant)
    out = sample_dir(cfg, variant)
    flights = pd.read_parquet(out / "flights.parquet")
    months = data.split_months(cfg, "train") + data.split_months(cfg, "validation")
    labels = data.read_label_ok(cfg, months[0], months[-1],
                                ["id_flight_key", "y_dep_delay", "y_dep_del15"])
    flights = flights.merge(labels, on="id_flight_key", how="left", validate="one_to_one")
    store = np.load(out / "triples.npy", mmap_mode="r")
    scale = embed.radar_scale(cfg, log)
    parts = {s: SampleData(store, flights.loc[flights["id_split"].eq(s), ["o_row", "d_row"]]
                           .to_numpy(), flights.loc[flights["id_split"].eq(s), "y_dep_delay"]
                           .to_numpy(np.float32), flights.loc[flights["id_split"].eq(s),
                                                              "y_dep_del15"].to_numpy(np.float32))
             for s in ("train", "validation")}
    train, valid = parts["train"], parts["validation"]
    median = float(np.median(train.y_delay))
    mae_scale = metrics.mae(train.y_delay, np.full(len(train.y_delay), median))
    dev = neural.device()
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    model = CnnHead(median, float(train.y_late.mean())).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    best, best_state, best_epoch, waited, history = math.inf, None, 0, 0, []
    started = time.perf_counter()
    for epoch in range(1, (fixed or max_epochs) + 1):
        model.train()
        t0 = time.perf_counter()
        order = rng.permutation(len(train.y_delay))
        for start in range(0, len(order), batch_size):
            idx = order[start:start + batch_size]
            images, present = _images(train, idx, scale, dev)
            y = torch.as_tensor(train.y_delay[idx], device=dev)
            y15 = torch.as_tensor(train.y_late[idx], device=dev)
            minutes, logit = model(images, present)
            loss = ((minutes - y).abs().mean() / mae_scale
                    + nn.functional.binary_cross_entropy_with_logits(logit, y15))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        scores = _scores(model, valid, scale, dev, mae_scale)
        history.append({"epoch": epoch, "seconds": time.perf_counter() - t0,
                        **{f"valid_{k}": v for k, v in scores.items()}})
        log(f"small CNN epoch {epoch}: valid loss {scores['loss']:.4f}, MAE "
            f"{scores['mae']:.2f}, ROC-AUC {scores['roc_auc']:.4f} "
            f"({history[-1]['seconds']:.0f} s)")
        if fixed:                       # nothing chosen: the last epoch is kept
            best_epoch, best_state = epoch, copy.deepcopy(model.cnn.state_dict())
            continue
        if scores["loss"] < best - 1e-4:
            best, best_epoch, waited = scores["loss"], epoch, 0
            best_state = copy.deepcopy(model.cnn.state_dict())
        else:
            waited += 1
            if waited >= patience:
                break
    path = encoder_file(cfg, variant)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, path)
    train_months = flight_month(flights.loc[flights["id_split"].eq("train"), "id_flight_key"])
    info = {"variant": variant, "best_epoch": best_epoch, "epochs": len(history),
            "early_stopping": "validation sample" if fixed is None else
            f"none: {fixed} epochs = best epoch of {VARIANTS[variant]['epochs_from']}",
            "history": history, "seconds": round(time.perf_counter() - started, 1),
            "device": str(dev), "train_flights": len(train.y_delay),
            "train_months": [train_months.min(), train_months.max()],
            "valid_flights": len(valid.y_delay), "lr": lr, "batch_size": batch_size,
            "encoder_file": str(path)}
    train_log_file(cfg, variant).write_text(json.dumps(info, indent=2), encoding="utf-8")
    return info


# ---- which flights an encoder learned from ------------------------------------------------------

class EncoderLeak(ValueError):
    """An encoder learned from (or was early-stopped on) a flight of the evaluation window."""


def encoder_training_flights(cfg: dict, encoder: str) -> pd.DataFrame:
    """id_flight_key, role ('train' = its weights learned from the flight, 'stopping' = used to
    choose its number of epochs) of every flight an encoder saw with its label. Frozen
    pretrained encoders (ResNet18 on ImageNet, MiniLM) saw none: empty table."""
    if encoder not in VARIANTS:
        return pd.DataFrame({"id_flight_key": pd.Series(dtype=str),
                             "role": pd.Series(dtype=str)})
    path = sample_dir(cfg, encoder) / "flights.parquet"
    if not path.exists():
        raise FileNotFoundError(f"no sample for {encoder}: python -m src.models.radar_cnn "
                                f"sample --variant {encoder}")
    flights = pd.read_parquet(path, columns=["id_flight_key", "id_split"])
    stops = VARIANTS[encoder]["epochs_from"] is None      # early stopping on the validation part
    role = np.where(flights["id_split"].eq("train"), "train",
                    "stopping" if stops else "reported")
    seen = pd.DataFrame({"id_flight_key": flights["id_flight_key"].to_numpy(), "role": role})
    return seen[seen["role"].ne("reported")].reset_index(drop=True)


def check_encoder_window(seen: pd.DataFrame, encoder: str, evaluate: tuple[str, str],
                         on_validation: bool) -> dict:
    """Refuse (EncoderLeak) when the encoder learned from a flight of the evaluation window, or
    chose its number of epochs on one while that window is not the validation split (early
    stopping on validation is the rule of every Phase 3 model). Returns what was checked."""
    window = set(months_between(*evaluate))
    month = flight_month(seen["id_flight_key"])
    trained = int((seen["role"].eq("train") & month.isin(window)).sum())
    stopped = int((seen["role"].eq("stopping") & month.isin(window)).sum())
    if trained:
        raise EncoderLeak(f"encoder {encoder} learned from {trained:,} flights of the "
                          f"evaluation window {evaluate[0]} -> {evaluate[1]}: use an encoder "
                          "trained without those months (e.g. small_cnn_summer)")
    if stopped and not on_validation:
        raise EncoderLeak(f"encoder {encoder} chose its number of epochs on {stopped:,} flights "
                          f"of the evaluation window {evaluate[0]} -> {evaluate[1]}")
    train_months = month[seen["role"].eq("train")]
    return {"encoder": encoder, "training_flights": int(seen["role"].eq("train").sum()),
            "training_months": [train_months.min(), train_months.max()]
            if len(train_months) else [],
            "training_flights_in_window": trained,
            "early_stopping_flights_in_window": stopped}


# ---- command line -------------------------------------------------------------------------------

def main(argv=None) -> None:
    import argparse

    from src.ingest.utils import load_config
    from src.models import report
    from src.models.tracking import PeakMemory, mlflow_setup

    p = argparse.ArgumentParser(description="The small radar CNN trained from scratch.")
    p.add_argument("what", choices=["sample", "train"])
    p.add_argument("--variant", default=MAIN, choices=sorted(VARIANTS))
    p.add_argument("--experiment", default="phase3_unimodal")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args(argv)
    cfg = load_config()

    def log(text):
        print(f"[{pd.Timestamp.now():%H:%M:%S}] {text}", flush=True)

    if args.what == "sample":
        write_sample(cfg, args.variant, args.workers, log)
        return
    rule = report.decision_rule(topic=report.ENCODER_RULE_TOPIC)    # step 0: rule first
    mlflow = mlflow_setup(cfg, args.experiment)
    with mlflow.start_run(run_name=f"{args.variant}_encoder") as run, PeakMemory() as memory:
        mlflow.set_tags({"phase": "3", "step": "3.3", "kind": "encoder",
                         "variant": args.variant})
        mlflow.log_params({"sample_train": SAMPLE_FLIGHTS["train"], "seed": SEED,
                           "sample_validation": SAMPLE_FLIGHTS["validation"], "emb": EMB,
                           "train_end": VARIANTS[args.variant]["train_end"] or "",
                           "epochs_from": VARIANTS[args.variant]["epochs_from"] or ""})
        mlflow.log_text(rule, "selection_rule.md")
        info = train_cnn(cfg, args.variant, log=log)
        for row in info["history"]:
            mlflow.log_metrics({k: v for k, v in row.items() if k.startswith("valid_")},
                               step=row["epoch"])
        mlflow.log_metrics({"best_epoch": info["best_epoch"], "train_seconds": info["seconds"]})
    mlflow.start_run(run_id=run.info.run_id)
    mlflow.log_metric("peak_memory_gb", memory.gb)
    mlflow.end_run()
    log(f"{args.variant} trained: kept epoch {info['best_epoch']} of {info['epochs']} "
        f"({info['early_stopping']}), {info['seconds']:.0f} s, MLflow run {run.info.run_id}")


if __name__ == "__main__":
    main()
