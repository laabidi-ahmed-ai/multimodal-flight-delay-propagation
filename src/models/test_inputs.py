"""Phase 4 part 3, step 1: the inputs of the test months, built once with the FROZEN encoders
and preprocessing, into NEW files.

Order, enforced here:
1. the freeze verifies (every frozen model and encoder file exists with its SHA-256); stop
   otherwise;
2. parity on the last validation month: this code rebuilds its units and rotation legs and
   re-encodes a sample of its texts and radar units; they must equal the frozen ones (units and
   legs exactly, embeddings up to GPU rounding: cosine >= MIN_COSINE);
3. the test months (the test split months with a Gold file): units, MiniLM text caches, radar
   caches (the encoders the frozen models read, the frozen radar scale) and rotation legs (the
   parity with Gold is checked on every month), all under <phase3_dir>/test_months/, same layout
   as phase3_dir (units/, cache/). The size and time of every file in the frozen units/ and
   cache/ folders are recorded before and must be unchanged after;
4. the freeze verifies again; match rates per month and the groups of the test flights (storm
   day, April 2026 radar gap) are written.

The unchanged build functions of Phase 3 do the work (units.build_units, embed.embed_texts,
embed.embed_radar, rotation.build_rotation_legs), called on a copy of the config whose
phase3_dir is the test folder. Only values known at T_pred are built (Gold's own rules, checked
by the same schemas); no test label is read. The test scores come later
(src/models/test_scoring.py).

Usage (repo root, inside the venv):
    python -m src.models.test_inputs
Writes <phase3_dir>/test_months/ (units/, cache/, parity.json, test_inputs_log.json) and
<results_dir>/phase4_test_flights.parquet. Resumable: finished parts are kept.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.compute as pc
import pyarrow.parquet as pq

from src.features import radar_image
from src.ingest.utils import load_config
from src.models import data, embed, fusion, production, rotation, units
from src.models.tracking import results_dir
from src.models.train_baselines import say, to_json
from src.transform.silver_io import Timer

TEST_FOLDER = "test_months"
PARITY_FOLDER = "_parity"
LOG_FILE = "test_inputs_log.json"
PARITY_FILE = "parity.json"
FLIGHTS_FILE = "phase4_test_flights.parquet"
PARITY_TEXTS = 1000             # validation units re-encoded per text cache
PARITY_DAYS = 2                 # validation days whose radar units are re-encoded
MIN_COSINE = 0.999              # re-encoded vs cached embedding (float16, GPU rounding)
SEED = 2026
MISSING_IMAGE = "image missing on server"
FLIGHT_COLUMNS = ["id_flight_key", "id_date", "id_origin", "aux_origin_storm_day",
                  *[f"aux_{s}_radar_status_lag{lag}" for s in "od" for lag in radar_image.LAGS]]


# ---- where the test inputs go -------------------------------------------------------------------

def test_root(cfg: dict) -> Path:
    return units.phase3_dir(cfg) / TEST_FOLDER


def test_cfg(cfg: dict, folder: Path | None = None) -> dict:
    """A copy of the config whose phase3_dir is the test folder (or `folder`): units.units_dir,
    embed.cache_dir and rotation.legs_file then point inside it, so the unchanged Phase 3 build
    functions write there and nowhere else."""
    return {**cfg, "phase3_dir": str(folder or test_root(cfg))}


def frozen_dirs(cfg: dict) -> list[Path]:
    """The folders of the frozen Phase 3 inputs (train + validation units, caches, encoders)."""
    return [units.units_dir(cfg), embed.cache_dir(cfg)]


def frozen_files(manifest: dict) -> set[Path]:
    """Every file listed in the freeze (models and encoders)."""
    records = [r for e in manifest["models"] for r in e["files"].values()]
    records += list(manifest.get("encoders", {}).values())
    return {Path(r["path"]).resolve() for r in records}


def check_new_path(path: Path, cfg: dict, manifest: dict) -> Path:
    """Stop unless `path` is outside the frozen folders (not inside them, not one of their
    parents) and is neither a file listed in the freeze nor a parent of one: the test inputs
    are only ever written to new files."""
    path = Path(path).resolve()
    for folder in frozen_dirs(cfg):
        folder = folder.resolve()
        if path == folder or folder in path.parents or path in folder.parents:
            raise ValueError(f"{path} overlaps the frozen folder {folder}")
    for listed in frozen_files(manifest):
        if path == listed or path in listed.parents:
            raise ValueError(f"{path} would touch the frozen file {listed}")
    return path


def test_months(cfg: dict) -> list[str]:
    """The test split months that have a Gold file (the split runs to 2026-10, Gold to the last
    BTS month published)."""
    on_disk = set(data.gold_months_on_disk(cfg))
    months = [m for m in data.split_months(cfg, "test") if m in on_disk]
    if not months:
        raise FileNotFoundError("no Gold file for a test month")
    return months


def snapshot(cfg: dict) -> dict[str, list[int]]:
    """Size and modification time (ns) of every file in the frozen units/ and cache/ folders."""
    out = {}
    for folder in frozen_dirs(cfg):
        for p in sorted(folder.rglob("*")):
            if p.is_file():
                st = p.stat()
                out[str(p)] = [st.st_size, st.st_mtime_ns]
    return out


def changed_files(before: dict, after: dict) -> list[str]:
    return sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))


def verify_freeze(cfg: dict) -> dict:
    """The freeze manifest, after checking every listed file (stops on any problem)."""
    manifest = production.read_freeze(cfg)
    problems = production.verify_manifest(manifest)
    if problems:
        raise RuntimeError(f"the freeze does not verify ({len(problems)} problems, first: "
                           f"{problems[:3]}): nothing is built or scored")
    return manifest


def freeze_sha(cfg: dict) -> str:
    return production.sha256(results_dir(cfg) / production.FREEZE_FILE)


def inputs_needed(manifest: dict) -> tuple[list[tuple[str, str]], list[str]]:
    """(text caches (unit type, form), radar encoders) the frozen models read: the fusion and
    XGBoost + embeddings use the decoded sentences and ResNet18, the Phase 3 models their own."""
    forms, encoders = {fusion.TEXT_FORM}, {fusion.RADAR_ENCODER}
    for e in manifest["models"]:
        if e["family"] == "phase3":
            s = e["settings"]
            if s.get("kind") == "text":
                forms.add(s["representation"])
            if s.get("kind") == "radar":
                encoders.add(s["encoder"])
    return [(u, f) for u in ("metar", "taf") for f in sorted(forms)], sorted(encoders)


def write_json(path: Path, content: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(to_json(content), indent=2), encoding="utf-8")
    tmp.replace(path)


# ---- parity on a validation month ---------------------------------------------------------------

def _differ(a: pd.Series, b: pd.Series) -> int:
    """Rows where two columns differ (both missing = equal)."""
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    both_missing = a.isna() & b.isna()
    return int((~both_missing & (a.astype(object) != b.astype(object))).sum())


def _frozen_rows(path: Path, key: str, keys) -> pd.DataFrame:
    """The rows of a frozen Parquet file whose `key` is in `keys` (read only, row group by row
    group)."""
    return pq.read_table(path, filters=[(key, "in", [str(k) for k in set(keys)])]).to_pandas()


def parity_units(cfg: dict, pcfg: dict, month: str, log) -> dict:
    """Units of one validation month rebuilt by this code vs the frozen unit files."""
    units.build_units(pcfg, month, month, log=log, allow_test=True)
    new_dir, old_dir = units.units_dir(pcfg), units.units_dir(cfg)
    new = pd.read_parquet(new_dir / "flight_units.parquet")
    old = _frozen_rows(old_dir / "flight_units.parquet", "id_flight_key", new["id_flight_key"])
    both = new.merge(old, on="id_flight_key", how="left", suffixes=("", "_frozen"),
                     validate="one_to_one")
    out = {"month": month, "flights": len(new),
           "flights_missing_in_frozen": int(both["id_split_frozen"].isna().sum()),
           "slot_mismatches": {s: _differ(both[s], both[f"{s}_frozen"]) for s in units.SLOTS}}
    for unit_type, columns in (("metar", ["raw", "decoded"]), ("taf", ["raw", "decoded"]),
                               ("radar", ["hour_utc"])):
        fresh = pd.read_parquet(new_dir / f"{unit_type}_units.parquet",
                                columns=["unit_key", *columns])
        frozen = _frozen_rows(old_dir / f"{unit_type}_units.parquet", "unit_key",
                              fresh["unit_key"])[["unit_key", *columns]]
        m = fresh.merge(frozen, on="unit_key", how="left", suffixes=("", "_frozen"))
        out[f"{unit_type}_units"] = len(fresh)
        out[f"{unit_type}_mismatches"] = int(sum(_differ(m[c], m[f"{c}_frozen"])
                                                 for c in columns))
    out["passed"] = (out["flights_missing_in_frozen"] == 0
                     and not any(out["slot_mismatches"].values())
                     and not any(out[f"{u}_mismatches"] for u in ("metar", "taf", "radar")))
    return out


def parity_rotation(cfg: dict, pcfg: dict, month: str, log) -> dict:
    """Rotation legs of one validation month rebuilt by this code (with the neighbour months
    read as the test build reads them) vs the frozen legs."""
    rotation.build_rotation_legs(pcfg, month, month, log=log, allow_test=True)
    new = rotation.read_legs(pcfg, [month]).sort_values(["id_flight_key", "seq_pos"],
                                                        ignore_index=True)
    old = rotation.read_legs(cfg, [month]).sort_values(["id_flight_key", "seq_pos"],
                                                       ignore_index=True)
    out = {"month": month, "legs": len(new), "legs_frozen": len(old)}
    if len(new) == len(old):
        out["mismatches"] = {c: _differ(new[c], old[c]) for c in old.columns}
    else:
        out["mismatches"] = {"rows": abs(len(new) - len(old))}
    out["passed"] = len(new) == len(old) and not any(out["mismatches"].values())
    return out


def _compare_embeddings(fresh: np.ndarray, cached: np.ndarray) -> dict:
    a, b = fresh.astype(np.float32), cached.astype(np.float32)
    cos = (a * b).sum(1) / np.maximum(np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1),
                                      1e-12)
    return {"rows": len(a), "max_abs_diff": float(np.abs(a - b).max()),
            "min_cosine": float(cos.min()), "identical_rows": int((a == b).all(1).sum())}


def parity_texts(cfg: dict, forms, dev, log) -> dict:
    """A sample of validation units of every text cache re-encoded with the frozen MiniLM."""
    model = embed.text_encoder(dev.type)
    rng = np.random.default_rng(SEED)
    out = {}
    for unit_type, form in forms:
        usage = pd.read_parquet(units.units_dir(cfg) / f"{unit_type}_units.parquet",
                                columns=["unit_key", "in_validation"])
        keys = usage.loc[usage["in_validation"], "unit_key"].to_numpy()
        pick = set(rng.choice(keys, size=min(PARITY_TEXTS, len(keys)), replace=False))
        texts = embed.unit_texts(cfg, unit_type, form)
        distinct = embed.unique_texts(texts.loc[texts["unit_key"].isin(pick), "text"])
        fresh = model.encode(distinct["text"].tolist(), batch_size=512, convert_to_numpy=True,
                             show_progress_bar=False).astype(np.float16)
        cached = _frozen_rows(embed.text_cache_file(cfg, unit_type, form), "text_sha",
                              distinct["text_sha"])
        dim = embed.TEXT_DIM
        matrix = {s: np.frombuffer(e, dtype=np.float16, count=dim)
                  for s, e in zip(cached["text_sha"], cached["emb"], strict=True)}
        out[f"{unit_type}_{form}"] = _compare_embeddings(
            fresh, np.stack([matrix[s] for s in distinct["text_sha"]]))
        log(f"parity {unit_type} {form}: {out[f'{unit_type}_{form}']}")
    return out


def parity_radar(cfg: dict, encoders, dev, log) -> dict:
    """Every radar unit of a few validation days re-encoded with each frozen encoder, in the
    order and batches of the original pass (embed.embed_radar: one day at a time)."""
    table = pd.read_parquet(units.units_dir(cfg) / "radar_units.parquet",
                            columns=["unit_key", "hour_utc", "in_validation"])
    table["day"] = table["hour_utc"].dt.floor("D")
    month = data.split_months(cfg, "validation")[-1]
    days = sorted(table.loc[table["in_validation"]
                            & table["hour_utc"].dt.strftime("%Y-%m").eq(month), "day"].unique())
    rng = np.random.default_rng(SEED)
    chosen = sorted(rng.choice(days, size=min(PARITY_DAYS, len(days)), replace=False))
    scale = embed.radar_scale(cfg)
    nets = {e: embed.radar_encoder(cfg, e, dev) for e in encoders}
    out = {e: [] for e in encoders}
    for day in chosen:
        keys = table.loc[table["day"].eq(day), "unit_key"].tolist()      # original order
        embs, _ = embed.encode_triples_many(nets, embed.read_day_triples(cfg, day, keys), scale,
                                            dev)
        part = f"part_{pd.Timestamp(day):%Y_%m}.parquet"
        for e in encoders:
            cached = _frozen_rows(embed.radar_cache_dir(cfg, e) / part, "unit_key", keys)
            dim = embed.RADAR_DIMS[e]
            matrix = {k: np.frombuffer(v, dtype=np.float16, count=dim)
                      for k, v in zip(cached["unit_key"], cached["emb"], strict=True)}
            out[e].append(_compare_embeddings(embs[e], np.stack([matrix[k] for k in keys])))
    result = {"days": [str(pd.Timestamp(d).date()) for d in chosen]}
    for e, parts in out.items():
        result[e] = {"rows": sum(p["rows"] for p in parts),
                     "max_abs_diff": max(p["max_abs_diff"] for p in parts),
                     "min_cosine": min(p["min_cosine"] for p in parts),
                     "identical_rows": sum(p["identical_rows"] for p in parts)}
        log(f"parity radar {e}: {result[e]}")
    return result


def validation_parity(cfg: dict, manifest: dict, forms, encoders, log) -> dict:
    """Steps 2: the part-3 code reproduces the frozen inputs of the last validation month.
    Kept in <test folder>/parity.json; reused when it passed with the same freeze."""
    import torch

    path = test_root(cfg) / PARITY_FILE
    sha = freeze_sha(cfg)
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved.get("passed") and saved.get("freeze_sha256") == sha:
            log("parity on the validation month already passed with this freeze: reused")
            return saved
    folder = check_new_path(test_root(cfg) / PARITY_FOLDER, cfg, manifest)
    pcfg = test_cfg(cfg, folder)
    month = data.split_months(cfg, "validation")[-1]
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    with Timer() as t:
        result = {"freeze_sha256": sha, "month": month,
                  "units": parity_units(cfg, pcfg, month, log),
                  "rotation": parity_rotation(cfg, pcfg, month, log),
                  "text": parity_texts(cfg, forms, dev, log),
                  "radar": parity_radar(cfg, encoders, dev, log)}
    embeddings = [v for v in result["text"].values()] + [
        v for k, v in result["radar"].items() if k != "days"]
    result["min_cosine"] = min(v["min_cosine"] for v in embeddings)
    result["passed"] = bool(result["units"]["passed"] and result["rotation"]["passed"]
                            and result["min_cosine"] >= MIN_COSINE)
    result["seconds"] = t.seconds
    write_json(path, result)
    if not result["passed"]:
        raise RuntimeError(f"the part-3 code does not reproduce the frozen inputs of {month}: "
                           f"see {path}")
    log(f"parity on {month}: units and rotation legs identical, embeddings min cosine "
        f"{result['min_cosine']:.6f} ({t.seconds:.0f} s)")
    return result


# ---- the test flights and the match rates -------------------------------------------------------

def test_flights(cfg: dict, months: list[str]) -> pd.DataFrame:
    """One row per label_ok test flight: date, month, origin, storm day, and whether a radar
    frame of the origin / destination is missing because the image is missing on the server
    (the April 2026 gap). No label is read."""
    rows = data.read_label_ok(cfg, months[0], months[-1], FLIGHT_COLUMNS, allow_test=True)
    out = rows[["id_flight_key", "id_date", "id_origin", "aux_origin_storm_day"]].copy()
    out["id_origin"] = out["id_origin"].astype(str)
    out["month"] = out["id_date"].dt.strftime("%Y-%m")
    for side in "od":
        status = [rows[f"aux_{side}_radar_status_lag{lag}"].astype(object)
                  for lag in radar_image.LAGS]
        out[f"{side}_radar_gap"] = np.logical_or.reduce([s.eq(MISSING_IMAGE).to_numpy()
                                                         for s in status])
        out[f"{side}_radar_ok"] = np.logical_and.reduce([s.eq("ok").to_numpy() for s in status])
    out["radar_gap"] = out["o_radar_gap"] | out["d_radar_gap"]
    return out


def match_rates(tcfg: dict, flights: pd.DataFrame) -> list[dict]:
    """Per test month: flights, share with each slot present, share with earlier legs, radar
    gap flights."""
    fu = pd.read_parquet(units.units_dir(tcfg) / "flight_units.parquet")
    both = flights[["id_flight_key", "month", "radar_gap"]].merge(
        fu, on="id_flight_key", how="left", validate="one_to_one")
    if both["id_split"].isna().any():
        raise ValueError(f"{int(both['id_split'].isna().sum())} test flights have no units")
    with_legs = pq.read_table(rotation.legs_file(tcfg), columns=["id_flight_key"])
    both["rotation"] = both["id_flight_key"].isin(
        set(pc.unique(with_legs["id_flight_key"]).to_pylist()))
    rows = []
    for month, part in both.groupby("month"):
        rows.append({"month": month, "flights": len(part),
                     **{s: float(part[s].notna().mean()) for s in units.SLOTS},
                     "rotation": float(part["rotation"].mean()),
                     "radar_gap_flights": int(part["radar_gap"].sum())})
    return rows


# ---- the build ----------------------------------------------------------------------------------

def build(cfg: dict, *, workers: int = 6, log=say) -> dict:
    """Steps 1-4 of the module docstring. Returns the log (also written to the test folder)."""
    manifest = verify_freeze(cfg)                                       # 1. stop otherwise
    sha = freeze_sha(cfg)
    months = test_months(cfg)
    root = check_new_path(test_root(cfg), cfg, manifest)
    root.mkdir(parents=True, exist_ok=True)
    tcfg = test_cfg(cfg)
    forms, encoders = inputs_needed(manifest)
    before = snapshot(cfg)
    log(f"test months {months[0]} -> {months[-1]}; inputs -> {root}; text caches {forms}; "
        f"radar encoders {encoders}")
    info: dict = {"freeze_sha256": sha, "months": months, "root": str(root),
                  "text_caches": forms, "radar_encoders": encoders}
    with Timer() as total:
        info["parity"] = validation_parity(cfg, manifest, forms, encoders, log)   # 2.
        with Timer() as t:                                                   # 3. units
            units_log = units.units_dir(tcfg) / "units_log.json"
            done = (units_log.exists() and json.loads(units_log.read_text(encoding="utf-8"))
                    .get("months") == [months[0], months[-1]])
            if not done:
                units.build_units(tcfg, months[0], months[-1], log=log, allow_test=True)
            info["units"] = json.loads(units_log.read_text(encoding="utf-8"))
        info["units_seconds"] = t.seconds
        info["text"] = [embed.embed_texts(tcfg, u, f, log=log) for u, f in forms]
        info["radar"] = embed.embed_radar(tcfg, encoders, workers=workers, log=log,
                                          scale=embed.radar_scale(cfg), encoder_cfg=cfg)
        info["rotation"] = rotation.build_rotation_legs(tcfg, months[0], months[-1], log=log,
                                                        allow_test=True)
        flights = test_flights(cfg, months)                                 # 4.
        out = results_dir(cfg) / FLIGHTS_FILE
        flights.to_parquet(out.with_suffix(".parquet.part"), index=False)
        out.with_suffix(".parquet.part").replace(out)
        info["flights"] = {"file": str(out), "rows": len(flights),
                           "radar_gap": int(flights["radar_gap"].sum()),
                           "origin_radar_gap": int(flights["o_radar_gap"].sum()),
                           "storm_day": int(flights["aux_origin_storm_day"].sum())}
        info["match_rates"] = match_rates(tcfg, flights)
    changed = changed_files(before, snapshot(cfg))
    if changed:
        raise RuntimeError(f"{len(changed)} frozen input files changed during the build "
                           f"(first: {changed[:3]})")
    verify_freeze(cfg)
    if freeze_sha(cfg) != sha:
        raise RuntimeError("the freeze file changed during the build")
    info.update(frozen_inputs_unchanged=len(before), complete=True, seconds=total.seconds,
                created=str(pd.Timestamp.now().floor("s")))
    write_json(root / LOG_FILE, info)
    log(f"test inputs done in {total.seconds:.0f} s: {len(flights):,} flights, "
        f"{info['flights']['radar_gap']:,} in the radar gap; {len(before):,} frozen files "
        "unchanged; the freeze verifies")
    return info


def read_log(cfg: dict) -> dict:
    path = test_root(cfg) / LOG_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run python -m src.models.test_inputs first")
    return json.loads(path.read_text(encoding="utf-8"))


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build the test-month inputs with the frozen "
                                            "encoders (Phase 4 part 3).")
    p.add_argument("--workers", type=int, default=max(1, min(6, (os.cpu_count() or 2) - 2)))
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    build(load_config(), workers=args.workers)


if __name__ == "__main__":
    main()
