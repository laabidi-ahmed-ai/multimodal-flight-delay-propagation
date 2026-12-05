"""Phase 4 part 2: the fusion runs that measure what each modality adds (validation only).

Every configuration uses the architecture the fusion rule chose (cross-attention, notebook 06
§1) and is trained at seeds 2026, 2027 and 2028. They are reported, never used to choose:
- the 15 non-empty combinations of {tabular, rotation, text, radar} (leaving out text or radar
  removes the slots only: the parsed METAR / TAF and radar numbers stay among the tabular
  inputs; "text only" / "radar only" have no tabular input at all);
- the full fusion without the destination weather (--no-destination);
- three models with a whole source removed (--drop-source): no radar source (no radar slots
  and no x_*_radar_* input), no text source (no text slots and no METAR / TAF input), no
  weather at all (tabular + rotation without any of those inputs).

The all-modality runs of part 1 (p4_cross_attention_s<seed>_v2) are reused, not trained again.

The queue runs one fusion at a time, each in its own process (python -m src.models.fusion),
seed 2026 for every configuration first, then 2027, then 2028; the plan's ablation rows come
first inside a seed. A run whose metrics.json exists is skipped, so the queue can be stopped and
started again. Each run writes its own results folder when it ends; the queue also keeps
<results_dir>/_queue/phase4_part2.json (status, time, MAE of every job) and one UTF-8 log per
run in <results_dir>/_queue/logs/. To stop cleanly between two runs, create the file
<results_dir>/_queue/STOP (it is removed when the queue stops).

Usage (repo root, inside the venv):
    python -m src.models.ablation --dry-run           (the jobs and which are done)
    python -m src.models.ablation                     (run every missing job)
    python -m src.models.ablation --seeds 2026        (only one seed)
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from src.ingest.utils import REPO_ROOT, load_config
from src.models import report
from src.models.fusion import (
    BLOCKS,
    MODALITIES,
    SEEDS,
    FusionSpec,
    default_run_name,
)
from src.models.tracking import results_dir, run_dir

ARCH = "cross_attention"          # chosen by the architecture part of the fusion rule
MAX_FAILURES_IN_A_ROW = 2         # a systematic error stops the queue instead of every job failing


def config_label(spec: FusionSpec) -> str:
    """Short readable name of one configuration (the row label of the ablation tables)."""
    if spec.drop_sources:
        name = {("radar",): "Radar source removed", ("text",): "Text source removed",
                BLOCKS: "No weather source"}[spec.drop_sources]
    elif spec.modalities == MODALITIES:
        name = "All modalities"
    elif len(spec.modalities) == 3:
        missing = next(m for m in MODALITIES if m not in spec.modalities)
        name = f"Without {missing}" + (" slots" if missing in BLOCKS else "")
    else:
        name = " + ".join(m.capitalize() if i == 0 else m
                          for i, m in enumerate(spec.modalities)) + \
            (" only" if len(spec.modalities) == 1 else "")
    return name + (", no destination weather" if spec.no_destination else "")


def _combinations() -> list[FusionSpec]:
    """The 15 non-empty subsets of MODALITIES, largest first."""
    return [FusionSpec(c) for k in range(len(MODALITIES), 0, -1)
            for c in itertools.combinations(MODALITIES, k)]


# the plan's ablation rows first (docs/project_plan.md §10 step 4.3), then the other combinations
PRIORITY = [FusionSpec(), FusionSpec(("tabular", "rotation", "radar")),
            FusionSpec(("tabular", "rotation", "text")), FusionSpec(no_destination=True),
            FusionSpec(("tabular", "text", "radar")), FusionSpec(("tabular",)),
            FusionSpec(drop_sources=("radar",)), FusionSpec(drop_sources=("text",)),
            FusionSpec(drop_sources=BLOCKS)]
CONFIGS: list[FusionSpec] = PRIORITY + [s for s in _combinations() if s not in PRIORITY]


@dataclass(frozen=True)
class Job:
    run: str
    spec: FusionSpec
    seed: int

    def command(self) -> list[str]:
        """The fusion command of this job (its own process, so every run starts with a clean
        memory)."""
        cmd = [sys.executable, "-u", "-m", "src.models.fusion", "--arch", ARCH,
               "--seed", str(self.seed), "--run-name", self.run,
               "--modalities", *self.spec.modalities]
        if self.spec.no_destination:
            cmd.append("--no-destination")
        if self.spec.drop_sources:
            cmd += ["--drop-source", *self.spec.drop_sources]
        return cmd


def jobs(seeds=SEEDS) -> list[Job]:
    """Every configuration at the first seed, then at the next one, and so on."""
    return [Job(default_run_name(ARCH, spec, seed), spec, seed)
            for seed in seeds for spec in CONFIGS]


def is_done(cfg: dict, run: str) -> bool:
    return (run_dir(cfg, run) / "metrics.json").exists()


def queue_dir(cfg: dict) -> Path:
    return results_dir(cfg) / "_queue"


def check_architecture(cfg: dict) -> str:
    """The architecture the written rule gives on the saved part-1 runs; stops if it is not the
    one this queue trains."""
    from src.models import report_phase4

    rule = report.decision_rule(report.LEARNING_LOG, topic=report.FUSION_RULE_TOPIC)
    report_phase4.check_rule_text(rule)
    chosen, _ = report_phase4.choose_architecture(report_phase4.architecture_comparisons(cfg),
                                                  report_phase4.decision_maes(cfg))
    if chosen != ARCH:
        raise ValueError(f"the fusion rule now chooses {chosen}, not {ARCH}: update ARCH first")
    return chosen


def _state(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"jobs": {}}


def _save(path: Path, state: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=2), encoding="utf-8")
    tmp.replace(path)


def run_queue(cfg: dict, seeds=SEEDS, *, dry_run: bool = False, check: bool = True,
              runner=subprocess.run, log=print) -> dict:
    """Run every missing job in order (one at a time); returns the queue state."""
    todo = jobs(seeds)
    folder = queue_dir(cfg)
    state_file, stop_file = folder / "phase4_part2.json", folder / "STOP"
    done = [j for j in todo if is_done(cfg, j.run)]
    log(f"{len(todo)} jobs ({len(CONFIGS)} configurations x seeds {list(seeds)}), "
        f"{len(done)} already done, {len(todo) - len(done)} to run with {ARCH}")
    if dry_run:
        for j in todo:
            log(f"  {'done' if is_done(cfg, j.run) else 'todo'}  {j.run}  ({config_label(j.spec)})")
        return {"jobs": {j.run: "done" if is_done(cfg, j.run) else "todo" for j in todo}}
    if check:
        check_architecture(cfg)
    (folder / "logs").mkdir(parents=True, exist_ok=True)
    state = _state(state_file)
    failures, ran, seconds = 0, 0, []
    for k, j in enumerate(todo, start=1):
        if is_done(cfg, j.run):
            state["jobs"].setdefault(j.run, {"status": "done (found)"})
            continue
        if stop_file.exists():
            stop_file.unlink()
            log("STOP file found: queue stopped between two runs")
            break
        log_path = folder / "logs" / f"{j.run}.log"
        log(f"[{k}/{len(todo)}] {j.run} ({config_label(j.spec)}) -> {log_path}")
        started = time.perf_counter()
        with open(log_path, "w", encoding="utf-8") as out:
            result = runner(j.command(), cwd=REPO_ROOT, stdout=out, stderr=subprocess.STDOUT,
                            env={**os.environ, "PYTHONUTF8": "1"})
        took = time.perf_counter() - started
        ok = result.returncode == 0 and is_done(cfg, j.run)
        entry = {"status": "done" if ok else f"failed (exit {result.returncode})",
                 "seconds": round(took), "seed": j.seed, "label": config_label(j.spec),
                 "finished": str(pd.Timestamp.now().floor("s")), "log": str(log_path)}
        if ok:
            m = json.loads((run_dir(cfg, j.run) / "metrics.json").read_text(encoding="utf-8"))
            entry.update(mae=m["model"]["mae"], roc_auc=m["model"]["roc_auc"],
                         next_mae=m["next_leg"]["mae"])
            seconds.append(took)
            failures, ran = 0, ran + 1
        else:
            failures += 1
        state["jobs"][j.run] = entry
        _save(state_file, state)
        left = sum(not is_done(cfg, x.run) for x in todo)
        eta = f", about {left * sum(seconds) / len(seconds) / 3600:.1f} h left" if seconds else ""
        log(f"    {entry['status']} in {took / 60:.1f} min"
            + (f": MAE {entry['mae']:.3f}, ROC-AUC {entry['roc_auc']:.4f}" if ok else "")
            + f" | {left} jobs left{eta}")
        if failures >= MAX_FAILURES_IN_A_ROW:
            log(f"{failures} failures in a row: queue stopped (see the logs)")
            break
    state["last_stop"] = str(pd.Timestamp.now().floor("s"))
    _save(state_file, state)
    log(f"queue ended: {ran} runs trained in this session")
    return state


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase 4 part 2: the fusion ablation runs, one at "
                                            "a time, resumable (validation only).")
    p.add_argument("--seeds", nargs="+", type=int, default=list(SEEDS))
    p.add_argument("--dry-run", action="store_true", help="list the jobs and stop")
    return p.parse_args(argv)


def main(argv=None) -> None:
    args = parse_args(argv)
    cfg = load_config()

    def log(text: str) -> None:
        print(f"[{pd.Timestamp.now():%H:%M:%S}] {text}", flush=True)

    run_queue(cfg, tuple(args.seeds), dry_run=args.dry_run, log=log)


if __name__ == "__main__":
    main()
