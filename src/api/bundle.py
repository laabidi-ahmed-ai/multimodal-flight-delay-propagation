"""The bundle: one folder with everything the API reads, so the service needs no other data.

    python -m src.api.bundle

copies about 200 MB into <data_dir>/serving/ (or the folder named by the environment variable
AEROGUARD_BUNDLE):
    model.json              name, training period, thresholds, test results, limits
    rules.json              the config.yaml values the training data was built with
    airports.parquet        the airport table (codes, time zones, weather stations, hubs)
    routine_minutes.json    usual minute of each station's METAR
    radar_scale.json        dBZ mean / std of the training images
    xgboost/                the 3 XGBoost models and their inputs
    fusion/                 the cross-attention fusion, its settings and fitted preprocessing
    encoders/               ResNet18 weights and the MiniLM folder
    examples/               ready-made requests (src/api/examples.py)
    manifest.json           SHA-256 of every file above, written last

Every model file must have the SHA-256 written in the freeze (results_dir/phase4_freeze.json). At
start-up the API checks the folder against manifest.json and refuses to start on any difference: a
file missing, changed or added.
Nothing is trained, and no row of the test months is read: the test results in model.json are the
scores saved when the models were scored.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import pandas as pd

from src.ingest.utils import load_config
from src.models import fusion, production
from src.models.tracking import _outside_repo, run_dir
from src.transform.silver_io import connect, silver_dir

FOLDER_VARIABLE = "AEROGUARD_BUNDLE"
MANIFEST = "manifest.json"
RULE_KEYS = ("split", "t_pred_hours_before_departure", "chain_break_ground_time_hours",
             "availability_margin_minutes", "radar")
# What the user of a prediction must know (numbers: docs/results.md section 20, Limitations)
LIMITS = [
    "US domestic flights leaving one of the 10 hubs, seen 2 hours before departure.",
    "The delay is a median: it stays near 0 for most flights. The chance is what flags a risk.",
    "The size of a very long delay cannot be foreseen: 82 % of the test flights 3 hours late or "
    "more raised an alert, but their predicted delay stays near one hour.",
    "The next flight's delay was checked only where the aircraft left the destination again within "
    "4 hours (66 % of the test flights).",
    "In the test data the aircraft is the one that really flew, so the scores hold some hindsight: "
    "without the flights that look like an aircraft swap, the ROC-AUC is 0.835.",
    "Research prototype: a prediction is advice, not a decision.",
]


class BundleError(RuntimeError):
    """The bundle is missing, incomplete or changed: the API must not start."""


def bundle_dir() -> Path:
    """The folder named by AEROGUARD_BUNDLE, otherwise <data_dir>/serving (config.yaml)."""
    folder = os.environ.get(FOLDER_VARIABLE)
    return Path(folder) if folder else Path(load_config()["data_dir"]) / "serving"


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, content) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2, ensure_ascii=False, default=str),
                    encoding="utf-8")


# ---- the check made at every start-up ------------------------------------------------------------

def files_of(folder: Path) -> set[str]:
    """The files of the folder, without its manifest."""
    return {path.relative_to(folder).as_posix() for path in folder.rglob("*")
            if path.is_file()} - {MANIFEST}


def write_manifest(folder: Path, names) -> dict:
    """manifest.json: size and SHA-256 of the files `names`, those that were written on purpose."""
    manifest = {"created": str(pd.Timestamp.now().floor("s")),
                "files": {name: {"bytes": (folder / name).stat().st_size,
                                 "sha256": production.sha256(folder / name)}
                          for name in sorted(names)}}
    write_json(folder / MANIFEST, manifest)
    return manifest


def check(folder: Path) -> dict:
    """The manifest of the folder. BundleError unless it holds exactly the files of the manifest,
    unchanged."""
    if not (folder / MANIFEST).exists():
        raise BundleError(f"no {MANIFEST} in {folder}: build it with python -m src.api.bundle")
    manifest, here = read_json(folder / MANIFEST), files_of(folder)
    problems = [f"{name} was added (delete it)" for name in sorted(here - set(manifest["files"]))]
    for name, record in manifest["files"].items():
        if name not in here:
            problems.append(f"{name} is missing")
        elif production.sha256(folder / name) != record["sha256"]:
            problems.append(f"{name} has changed")
    if problems:
        raise BundleError(f"the bundle {folder} cannot be used: {'; '.join(problems)}. "
                          "Build it again with python -m src.api.bundle")
    return manifest


# ---- building it ---------------------------------------------------------------------------------

def frozen_files(freeze: dict) -> dict[str, dict]:
    """{name in the bundle: freeze record (path, SHA-256)} of the production model's files."""
    entries = {(e["run"], e["model"]): e["files"] for e in freeze["models"]}
    xgboost = entries[(production.XGB_RUN, "xgboost")]
    network = entries[(production.FUSION_RUN, "fusion")]
    encoders = freeze["encoders"]
    return {
        "xgboost/inputs.json": xgboost["inputs.json"],
        **{f"xgboost/{task}.ubj": xgboost[f"models/{task}.ubj"]
           for task in ("delay", "late15", "next_delay")},
        **{f"fusion/{name}": network[name] for name in ("model.pt", "settings.json",
                                                        "inputs.json")},
        "encoders/resnet18.pth": encoders[fusion.RADAR_ENCODER],
        "encoders/minilm/model.safetensors": encoders["minilm"],
        "radar_scale.json": encoders["radar_scale"]}


def copy_file(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, target)


def copy_models(folder: Path, freeze: dict) -> set[str]:
    """Copy the models and encoders and return their names; stop if a copy differs from the freeze.
    The small files next to the MiniLM weights (tokenizer, settings) are not in the freeze: copied
    as they are."""
    records = frozen_files(freeze)
    minilm = Path(records["encoders/minilm/model.safetensors"]["path"]).parent
    sources = {f"encoders/minilm/{name}": minilm / name for name in files_of(minilm)}
    sources |= {name: Path(record["path"]) for name, record in records.items()}
    for name, source in sources.items():
        copy_file(source, folder / name)
        if name in records and production.sha256(folder / name) != records[name]["sha256"]:
            raise BundleError(f"{source} is not the frozen file")
    return set(sources)


def routine_minutes(cfg: dict) -> dict[str, int]:
    """{station: usual minute of its METAR}, as computed on its whole history (Silver METAR)."""
    files = (silver_dir(cfg) / "metar" / "*.parquet").as_posix()
    rows = connect().execute(f"SELECT DISTINCT station, routine_minute FROM '{files}' "
                             "ORDER BY station").fetchall()
    if len(dict(rows)) != len(rows):
        raise BundleError("a station has two routine minutes in the Silver METAR files")
    return dict(rows)


def model_card(cfg: dict, freeze: dict) -> dict:
    """model.json: what GET /model shows. Every number is read from the saved results."""
    frozen = freeze["production"]
    saved = read_json(run_dir(cfg, frozen["run"]) / "test" / "metrics.json")
    scores, months = saved["model"], saved["run"]["months"]
    return {
        "name": frozen["run"], "description": frozen["label"],
        "weights": frozen["settings"]["weights"],
        "training_period": cfg["split"]["train"],
        "thresholds": {"watch": frozen["thresholds"]["cheapest_cost"],
                       "alert": frozen["thresholds"]["best_f1"],
                       "chosen_on": "validation, frozen before the test months were opened"},
        "test_results": {"months": f"{months[0]} to {months[1]}", "flights": scores["rows"],
                         "mae_min": round(scores["mae"], 2),
                         "roc_auc": round(scores["roc_auc"], 4),
                         "alert_precision": round(scores["precision"], 3),
                         "alert_recall": round(scores["recall"], 3),
                         "next_flight_mae_min": round(saved["next_leg"]["mae"], 2)},
        "limits": LIMITS}


def build(cfg: dict, folder: Path) -> dict:
    """Write the whole bundle and return its manifest. Files are replaced one by one and the
    manifest comes last: a half-built folder never passes the check. The manifest lists only the
    files written here, so a file added by hand stays refused after a new build."""
    from src.api import examples

    folder = _outside_repo(folder, "the bundle")
    freeze = production.read_freeze(cfg)
    names = copy_models(folder, freeze)
    copy_file(silver_dir(cfg) / "airports.parquet", folder / "airports.parquet")
    for name, content in {"routine_minutes.json": routine_minutes(cfg),
                          "rules.json": {key: cfg[key] for key in RULE_KEYS},
                          "model.json": model_card(cfg, freeze)}.items():
        write_json(folder / name, content)
        names.add(name)
    names |= {"airports.parquet"} | examples.write_examples(cfg, folder)
    return write_manifest(folder, names)


def main() -> None:
    argparse.ArgumentParser(description="Gather everything the API reads in one folder: "
                                        "AEROGUARD_BUNDLE or <data_dir>/serving.").parse_args()
    folder = bundle_dir()
    files = build(load_config(), folder)["files"]
    size = sum(record["bytes"] for record in files.values())
    print(f"bundle: {len(files)} files, {size / 1e6:.0f} MB -> {folder}")


if __name__ == "__main__":
    main()
