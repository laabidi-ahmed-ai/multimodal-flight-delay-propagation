"""Frozen encoders: each unit's embedding is computed once and cached as Parquet (Phase 3).

The encoders are frozen (never trained on our labels), so an embedding depends only on its
unit: each METAR report, TAF text and radar triple is encoded once, and every model joins the
flights to the cache through their unit keys (src/models/units.py) and trains only a small
head. Phase 4 adds the test-month units with the same encoders and the same radar scale.

Encoders (each download logged with its size and source):
- text: sentence-transformers/all-MiniLM-L6-v2 (384 numbers per text); identical texts are
  embedded once (key = SHA-1 of the text). Three text forms: raw, decoded and raw_stripped
  (computed from raw by src/features/weather_text.raw_stripped);
- radar: torchvision ImageNet networks with their last layer removed (ResNet18 512 numbers,
  EfficientNet-B0 1,280, ConvNeXt-Tiny 768), or the small CNN trained from scratch
  (src/models/radar_cnn.py, 128 numbers; small_cnn_summer = its twin for the summer runs). The
  same encoder embeds origin and destination units. Several encoders can be filled in one pass
  (the crop files are read once: reading sets the pace).

Files under <phase3_dir>/cache/:
  text/minilm/<metar|taf>_<raw|decoded|raw_stripped>.parquet   text_sha, emb
  radar/scale.json                                     dBZ mean / std of training units
  radar/<encoder>/part_YYYY_MM.parquet                 unit_key, emb (one file per month of
                                                       the newest frame, resumable)
emb = float16 bytes in a fixed-size binary column (width in the file metadata): much faster to
read than a list column, same size.
"""
from __future__ import annotations

import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from src.features import radar_image
from src.models import units
from src.transform.silver_io import Timer

TEXT_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
TEXT_DIM = 384
REPRESENTATIONS = ("raw", "decoded", "raw_stripped")
RADAR_DIMS = {"resnet18": 512, "small_cnn": 128, "small_cnn_summer": 128,
              "efficientnet_b0": 1280, "convnext_tiny": 768}
# Encoders computed in float32 (the others in float16 autocast; every cache is stored as
# float16). EfficientNet-B0 is numerically unstable on radar triples in float16: its embeddings
# drift far from the float32 ones, while ResNet18 and ConvNeXt-Tiny do not (docs/project_plan.md
# §23).
FP32_ENCODERS = {"efficientnet_b0"}
SCALE_UNITS = 3000          # training units read to measure the radar dBZ mean / std
SEED = 2026


def cache_dir(cfg: dict) -> Path:
    return units.phase3_dir(cfg) / "cache"


def text_cache_file(cfg: dict, unit_type: str, representation: str) -> Path:
    return cache_dir(cfg) / "text" / "minilm" / f"{unit_type}_{representation}.parquet"


def radar_cache_dir(cfg: dict, encoder: str) -> Path:
    return cache_dir(cfg) / "radar" / encoder


def unit_texts(cfg: dict, unit_type: str, representation: str) -> pd.DataFrame:
    """unit_key, text of every unit of one type in one text form (raw_stripped is computed from
    the raw column, the same way every time)."""
    if representation not in REPRESENTATIONS:
        raise ValueError(f"unknown text form {representation!r}: one of {REPRESENTATIONS}")
    column = "raw" if representation == "raw_stripped" else representation
    table = pd.read_parquet(units.units_dir(cfg) / f"{unit_type}_units.parquet",
                            columns=["unit_key", column])
    text = table[column]
    if representation == "raw_stripped":
        from src.features.weather_text import raw_stripped

        text = raw_stripped(text, unit_type)
    return pd.DataFrame({"unit_key": table["unit_key"], "text": text})


# ---- Parquet with float16 embeddings ------------------------------------------------------------

def write_embeddings(path: Path, keys, emb: np.ndarray, key_name: str) -> None:
    """keys + (n, dim) embeddings -> Parquet (float16 bytes per row), written atomically."""
    emb = np.ascontiguousarray(emb, dtype=np.float16)
    n, dim = emb.shape
    column = pa.FixedSizeBinaryArray.from_buffers(pa.binary(2 * dim), n,
                                                  [None, pa.py_buffer(emb.tobytes())])
    table = pa.table({key_name: pa.array(list(keys), type=pa.string()), "emb": column})
    table = table.replace_schema_metadata({"emb_dtype": "float16", "emb_dim": str(dim)})
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".parquet.part")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(path)


def read_embeddings(paths, key_name: str) -> tuple[np.ndarray, np.ndarray]:
    """(keys, (n, dim) float16 embeddings) of one or several cache files, in file order."""
    paths = [paths] if isinstance(paths, str | Path) else list(paths)
    if not paths:
        raise FileNotFoundError("no embedding file to read")
    table = pq.read_table([str(p) for p in paths])
    dim = int(pq.read_schema(paths[0]).metadata[b"emb_dim"])
    column = table.column("emb").combine_chunks()
    emb = np.frombuffer(column.buffers()[1], dtype=np.float16, count=len(column) * dim)
    return table.column(key_name).to_numpy(zero_copy_only=False), emb.reshape(-1, dim)


# ---- text ---------------------------------------------------------------------------------------

def unique_texts(texts: pd.Series) -> pd.DataFrame:
    """text_sha, text: each distinct text once, shortest first (similar lengths batch well),
    ties by SHA-1 so the order never changes between runs."""
    distinct = pd.DataFrame({"text": pd.unique(texts.dropna())})
    distinct["text_sha"] = [units.text_sha(t) for t in distinct["text"]]
    distinct["n_chars"] = distinct["text"].str.len()
    return distinct.sort_values(["n_chars", "text_sha"], ignore_index=True)[["text_sha",
                                                                           "text"]]


def text_encoder(dev: str):
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(TEXT_ENCODER, device=dev)
    if dev == "cuda":
        model.half()            # same embeddings up to float16 rounding, about twice as fast
    return model


def embed_texts(cfg: dict, unit_type: str, representation: str, *, batch_size: int = 512,
                chunk: int = 200_000, log=print) -> dict:
    """Embed every distinct text of one unit type ('metar' / 'taf') and representation
    ('raw' / 'decoded' / 'raw_stripped'). Resumable: finished chunks are kept in a _parts
    folder until the end."""
    import torch

    out = text_cache_file(cfg, unit_type, representation)
    if out.exists():
        log(f"{out.name} exists: nothing to do")
        return {"file": str(out), "skipped": True}
    table = unit_texts(cfg, unit_type, representation)
    distinct = unique_texts(table["text"])
    parts = out.with_name(out.stem + "_parts")
    parts.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = None
    with Timer() as timer:
        for i, start in enumerate(range(0, len(distinct), chunk)):
            part = parts / f"part_{i:05d}.parquet"
            if part.exists():
                continue
            model = model or text_encoder(dev)
            rows = distinct.iloc[start:start + chunk]
            emb = model.encode(rows["text"].tolist(), batch_size=batch_size,
                               convert_to_numpy=True, show_progress_bar=False)
            write_embeddings(part, rows["text_sha"], emb, "text_sha")
            log(f"{unit_type} {representation}: {start + len(rows):,} / {len(distinct):,} "
                "texts")
        files = sorted(parts.glob("part_*.parquet"))
        keys, emb = read_embeddings(files, "text_sha")
        write_embeddings(out, keys, emb, "text_sha")
        for f in files:
            f.unlink()
        parts.rmdir()
    info = {"file": str(out), "units": len(table), "distinct_texts": len(distinct),
            "seconds": timer.seconds, "device": dev, "bytes": out.stat().st_size,
            "encoder": TEXT_ENCODER}
    log(f"{out.name}: {len(distinct):,} distinct texts of {len(table):,} units, "
        f"{timer.seconds:.0f} s on {dev}, {out.stat().st_size / 1e6:.0f} MB")
    return info


def text_table(cfg: dict, unit_type: str, representation: str
               ) -> tuple[pd.Series, np.ndarray]:
    """(unit_key -> row, embedding matrix): the rows of the matrix are the cached texts; each
    unit points to the row of its text."""
    keys, emb = read_embeddings(text_cache_file(cfg, unit_type, representation), "text_sha")
    row_of_sha = pd.Series(np.arange(len(keys)), index=keys)
    table = unit_texts(cfg, unit_type, representation)
    sha = pd.Series([units.text_sha(t) for t in table["text"]], index=table.index)
    rows = sha.map(row_of_sha)
    if rows.isna().any():
        raise ValueError(f"{int(rows.isna().sum())} {unit_type} units have no cached "
                         f"{representation} embedding: run python -m src.models.embed first")
    return pd.Series(rows.to_numpy(dtype=np.int64), index=table["unit_key"].to_numpy()), emb


# ---- radar: reading triples ---------------------------------------------------------------------

def crop_day_file(cfg: dict, day: pd.Timestamp) -> Path:
    return Path(cfg["data_dir"]) / "raw" / "radar_crops" / f"{day:%Y}" / f"{day:%m}" \
        / f"{day:%Y%m%d}.npz"


def read_day_triples(cfg: dict, day: pd.Timestamp, unit_keys: list[str]) -> np.ndarray:
    """(n, 3, 128, 128) uint8 triples (dBZ in 0.5 steps, 255 = masked) of the units whose
    newest frame is on `day`, in the order of unit_keys. Reads the day file and, for the
    first two hours, the previous day's file (lag1 / lag2 cross midnight). Each crop is
    decompressed and reduced once even when several units share it."""
    needed = {key for unit in unit_keys for key in radar_image.lag_keys(unit)}
    frames: dict[str, np.ndarray] = {}
    for file_day in sorted({pd.Timestamp(k.rsplit("_", 1)[1][:8]) for k in needed}):
        with np.load(crop_day_file(cfg, file_day)) as z:
            for key in sorted(k for k in needed if k.rsplit("_", 1)[1][:8]
                              == f"{file_day:%Y%m%d}"):
                frames[key] = radar_image.crop_image(z[key])
    out = np.empty((len(unit_keys), len(radar_image.LAGS), radar_image.IMAGE_PX,
                    radar_image.IMAGE_PX), dtype=np.uint8)
    for i, unit in enumerate(unit_keys):
        out[i] = radar_image.to_bytes(np.stack([frames[k] for k in radar_image.lag_keys(unit)]))
    return out


def _read_day_job(job):
    cfg, day, keys = job
    return day, keys, read_day_triples(cfg, day, keys)


def radar_scale(cfg: dict, log=print) -> dict:
    """dBZ mean / standard deviation over SCALE_UNITS random TRAINING units (fixed seed),
    measured once and saved (radar/scale.json): the same scale for every encoder and, in
    Phase 4, for the test months."""
    path = cache_dir(cfg) / "radar" / "scale.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    table = pd.read_parquet(units.units_dir(cfg) / "radar_units.parquet")
    train = table[table["in_train"]]
    pick = train.sample(n=min(SCALE_UNITS, len(train)), random_state=SEED)
    stacks = []
    for day, part in pick.groupby(pick["hour_utc"].dt.floor("D")):
        stacks.append(radar_image.from_bytes(read_day_triples(cfg, day,
                                                              part["unit_key"].tolist())))
    mean, std = radar_image.fit_scale(np.concatenate(stacks))
    scale = {"mean_dbz": mean, "std_dbz": std, "units": len(pick), "seed": SEED,
             "from": "training units only"}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(scale, indent=2), encoding="utf-8")
    log(f"radar scale from {len(pick):,} training units: mean {mean:.2f} dBZ, std {std:.2f}")
    return scale


# ---- radar encoders -----------------------------------------------------------------------------

def imagenet_weights(name: str):
    """The torchvision ImageNet weights of a pretrained radar encoder (None for the small CNNs).
    Their url and downloaded size are logged in embed_log.json (weights_info)."""
    import torchvision.models as tvm

    return {"resnet18": tvm.ResNet18_Weights.IMAGENET1K_V1,
            "efficientnet_b0": tvm.EfficientNet_B0_Weights.IMAGENET1K_V1,
            "convnext_tiny": tvm.ConvNeXt_Tiny_Weights.IMAGENET1K_V1}.get(name)


def weights_info(name: str) -> dict | None:
    """Source url and size on disk of the ImageNet weights of `name` (after the download)."""
    import torch

    weights = imagenet_weights(name)
    if weights is None:
        return None
    path = Path(torch.hub.get_dir()) / "checkpoints" / Path(weights.url).name
    return {"url": weights.url, "file": str(path),
            "bytes": path.stat().st_size if path.exists() else None,
            "params": weights.meta.get("num_params")}


def radar_encoder(cfg: dict, name: str, dev):
    """The frozen encoder `name` in eval mode on `dev`. The ImageNet networks lose their last
    classification layer: ResNet18 -> 512 numbers, EfficientNet-B0 -> 1,280 (after its average
    pooling), ConvNeXt-Tiny -> 768 (after its final LayerNorm). All see the same normalised dBZ
    triples (radar scale of the training units), not ImageNet colour statistics."""
    import torch
    import torchvision

    if name == "resnet18":
        net = torchvision.models.resnet18(weights=imagenet_weights(name))
        net.fc = torch.nn.Identity()
    elif name == "efficientnet_b0":
        net = torchvision.models.efficientnet_b0(weights=imagenet_weights(name))
        net.classifier = torch.nn.Identity()
    elif name == "convnext_tiny":
        net = torchvision.models.convnext_tiny(weights=imagenet_weights(name))
        net.classifier[2] = torch.nn.Identity()      # keep LayerNorm2d + Flatten
    elif name in ("small_cnn", "small_cnn_summer"):
        from src.models.radar_cnn import SmallRadarCNN, encoder_file

        net = SmallRadarCNN()
        net.load_state_dict(torch.load(encoder_file(cfg, name), map_location="cpu"))
    else:
        raise ValueError(f"unknown radar encoder {name!r}")
    return net.eval().to(dev)


def encode_triples(net, stored: np.ndarray, scale: dict, dev, batch_size: int = 512
                   ) -> tuple[np.ndarray, int]:
    """uint8 triples -> (n, dim) float16 embeddings, number of masked pixels."""
    embs, masked = encode_triples_many({"net": net}, stored, scale, dev, batch_size)
    return embs["net"], masked


def encode_triples_many(nets: dict, stored: np.ndarray, scale: dict, dev,
                        batch_size: int = 512) -> tuple[dict, int]:
    """uint8 triples -> {name: (n, dim) float16 embeddings} for several encoders, number of
    masked pixels. Each batch is converted to normalised dBZ ONCE and fed to every encoder (the
    conversion on the CPU, not the GPU, sets the pace with the larger encoders)."""
    import torch

    out, masked = {name: [] for name in nets}, 0
    with torch.no_grad():
        for start in range(0, len(stored), batch_size):
            frames, n_masked = radar_image.normalise(
                radar_image.from_bytes(stored[start:start + batch_size]),
                scale["mean_dbz"], scale["std_dbz"])
            masked += n_masked
            x = torch.as_tensor(frames, device=dev)
            for name, net in nets.items():
                half = dev.type == "cuda" and name not in FP32_ENCODERS
                with torch.autocast(dev.type, dtype=torch.float16, enabled=half):
                    out[name].append(net(x).float().cpu().numpy().astype(np.float16))
    return {name: np.concatenate(parts) for name, parts in out.items()}, masked


def embed_radar(cfg: dict, encoders, *, workers: int = 6, log=print, scale: dict | None = None,
                encoder_cfg: dict | None = None) -> dict:
    """Embed every radar unit with each encoder of `encoders` (a name or a list), one Parquet
    part per encoder and month of the newest frame (a month whose parts all exist is skipped:
    resumable). Day files are read once by worker processes while the GPU (or CPU) runs every
    encoder on them.

    scale / encoder_cfg (test-month inputs of Phase 4 part 3): the frozen radar scale and the
    config whose cache holds the trained small CNNs, while `cfg` points to the folder of the
    new units and caches. By default both come from `cfg`."""
    import torch

    encoders = [encoders] if isinstance(encoders, str) else list(encoders)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    scale = scale or radar_scale(cfg, log)
    table = pd.read_parquet(units.units_dir(cfg) / "radar_units.parquet",
                            columns=["unit_key", "hour_utc"])
    table["day"] = table["hour_utc"].dt.floor("D")
    table["month"] = table["hour_utc"].dt.strftime("%Y_%m")
    out_dirs = {e: radar_cache_dir(cfg, e) for e in encoders}
    nets = {e: radar_encoder(encoder_cfg or cfg, e, dev) for e in encoders}
    totals = {e: {"units": 0, "masked_pixels": 0, "months_done": 0} for e in encoders}
    with Timer() as timer, ProcessPoolExecutor(max_workers=workers) as pool:
        for month, rows in table.groupby("month"):
            todo = [e for e in encoders if not (out_dirs[e] / f"part_{month}.parquet").exists()]
            if not todo:
                continue
            jobs = [(cfg, day, part_rows["unit_key"].tolist())
                    for day, part_rows in rows.groupby("day")]
            keys, embs = [], {e: [] for e in todo}
            with Timer() as t:
                for _day, day_keys, stored in pool.map(_read_day_job, jobs):
                    keys += day_keys
                    day_embs, masked = encode_triples_many({e: nets[e] for e in todo}, stored,
                                                           scale, dev)
                    for e in todo:
                        embs[e].append(day_embs[e])
                        totals[e]["masked_pixels"] += masked
            for e in todo:
                write_embeddings(out_dirs[e] / f"part_{month}.parquet", keys,
                                 np.concatenate(embs[e]), "unit_key")
                totals[e]["units"] += len(keys)
                totals[e]["months_done"] += 1
            log(f"radar {', '.join(todo)} {month}: {len(keys):,} units ({t.seconds:.0f} s)")
    for e in encoders:
        parts = sorted(out_dirs[e].glob("part_*.parquet"))
        totals[e].update(seconds=timer.seconds, device=str(dev), encoder=e,
                         encoded_with=encoders, weights=weights_info(e),
                         units_on_disk=sum(pq.ParquetFile(p).metadata.num_rows for p in parts),
                         compute="float32" if e in FP32_ENCODERS or dev.type != "cuda"
                         else "float16 autocast", stored="float16",
                         note="units / masked_pixels / seconds = months encoded in this run",
                         bytes=sum(p.stat().st_size for p in out_dirs[e].glob("part_*.parquet")))
        (out_dirs[e] / "embed_log.json").write_text(json.dumps(totals[e], indent=2),
                                                    encoding="utf-8")
        log(f"radar {e}: {totals[e]['units']:,} units embedded, "
            f"{totals[e]['masked_pixels']} masked pixels")
    log(f"radar embedding pass done in {timer.seconds:.0f} s")
    return totals


def radar_table(cfg: dict, encoder: str) -> tuple[pd.Series, np.ndarray]:
    """(unit_key -> row, embedding matrix) of one radar encoder."""
    files = sorted(radar_cache_dir(cfg, encoder).glob("part_*.parquet"))
    keys, emb = read_embeddings(files, "unit_key")
    return pd.Series(np.arange(len(keys)), index=keys), emb


# ---- command line -------------------------------------------------------------------------------

def main(argv=None) -> None:
    """python -m src.models.embed text            (MiniLM: METAR / TAF, raw / decoded /
                                                  raw_stripped; existing caches are skipped)
       python -m src.models.embed radar --encoder resnet18
       python -m src.models.embed radar --encoder small_cnn small_cnn_summer
                                    (after both small CNNs are trained; one reading pass)"""
    import argparse

    from src.ingest.utils import load_config

    p = argparse.ArgumentParser(description="Compute the Phase 3 embedding caches.")
    p.add_argument("what", choices=["text", "radar"])
    p.add_argument("--encoder", nargs="+", default=["resnet18"], choices=sorted(RADAR_DIMS))
    p.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    args = p.parse_args(argv)
    cfg = load_config()

    def log(text):
        print(f"[{pd.Timestamp.now():%H:%M:%S}] {text}", flush=True)

    if args.what == "text":
        infos = [embed_texts(cfg, u, r, log=log) for u in ("metar", "taf")
                 for r in REPRESENTATIONS]
        infos = [i for i in infos if not i.get("skipped")]
        path = cache_dir(cfg) / "text" / "minilm" / "embed_log.json"
        old = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
        path.write_text(json.dumps(old + infos, indent=2), encoding="utf-8")
    else:
        embed_radar(cfg, args.encoder, workers=args.workers, log=log)


if __name__ == "__main__":
    main()
