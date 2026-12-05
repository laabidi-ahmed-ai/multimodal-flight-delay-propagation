"""Where the Phase 2 results go, and the time / memory measures logged with every run.

- MLflow tracking: config mlflow_tracking_uri (a folder under data_dir). Recent MLflow versions
  keep the file store only behind MLFLOW_ALLOW_FILE_STORE=true, set here before MLflow opens it.
  To look at the runs: set MLFLOW_ALLOW_FILE_STORE=true, then
  mlflow ui --backend-store-uri file:///<data_dir>/mlruns
- Saved results: <results_dir>/<run_name>/ (config results_dir, under data_dir).
- Both locations are refused if they point inside the repo (Golden rule 9).
"""
from __future__ import annotations

import os
import threading
from pathlib import Path
from urllib.parse import unquote, urlparse

import psutil

from src.ingest.utils import REPO_ROOT


def _outside_repo(path: Path, what: str) -> Path:
    path = path.resolve()
    if path == REPO_ROOT or REPO_ROOT in path.parents:
        raise ValueError(f"{what} points inside the repo ({path}): data never goes there")
    return path


def results_dir(cfg: dict) -> Path:
    """<results_dir> from config.yaml (never inside the repo)."""
    return _outside_repo(Path(cfg["results_dir"]), "results_dir")


def run_dir(cfg: dict, run_name: str) -> Path:
    return results_dir(cfg) / run_name


def tracking_path(uri: str) -> Path:
    """The folder of a file:/// MLflow URI (file:///C:/data/x -> C:/data/x)."""
    parsed = urlparse(uri)
    if parsed.scheme != "file":
        raise ValueError(f"mlflow_tracking_uri must be a file:/// URI, got {uri!r}")
    return Path(unquote(parsed.path).lstrip("/") if os.name == "nt" else unquote(parsed.path))


def mlflow_setup(cfg: dict, experiment: str):
    """Point MLflow at the tracking folder of config.yaml, select (or create) the experiment and
    return the mlflow module. Imported here, not at the top: the tests never need MLflow."""
    uri = cfg["mlflow_tracking_uri"]
    _outside_repo(tracking_path(uri), "mlflow_tracking_uri")
    os.environ.setdefault("MLFLOW_ALLOW_FILE_STORE", "true")
    import mlflow

    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment)
    return mlflow


class PeakMemory:
    """with PeakMemory() as m: ...   ->   m.gb = the largest memory this process used inside the
    block (resident set / working set, in GB = 10^9 bytes), sampled every 0.1 s by a background
    thread. XGBoost releases Python's lock while it trains, so the thread keeps sampling."""

    def __init__(self, every_s: float = 0.1):
        self.every_s = every_s
        self.gb = 0.0

    def __enter__(self):
        self._process = psutil.Process()
        self._peak = self._process.memory_info().rss
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._watch, daemon=True)
        self._thread.start()
        return self

    def _watch(self) -> None:
        while not self._stop.wait(self.every_s):
            self._peak = max(self._peak, self._process.memory_info().rss)

    def __exit__(self, *exc):
        self._stop.set()
        self._thread.join()
        self._peak = max(self._peak, self._process.memory_info().rss)
        self.gb = round(self._peak / 1e9, 2)
        return False


def process_peak_gb() -> float:
    """Largest memory of this process since it started (Windows: peak working set)."""
    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 1e9, 2)
