"""Orchestrator: runs the agents in order, skipping stages whose outputs are fresh.

`python -m logpulse.orchestrator [--from STAGE] [--to STAGE] [--force] [--dry-run]`
A stage runs when an output is missing or older than an input. Each run is appended
to data/processed/run_log.json. Stops at the first failing stage.
"""
from __future__ import annotations

# Set before any numpy import: Windows spawns workers that re-import this module, and
# many BLAS threads per worker exhaust memory. Keep this file free of heavy imports.
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import argparse  # noqa: E402
import importlib  # noqa: E402
import json  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

from logpulse import config as C

PROC = C.PROC
RUN_LOG = C.RUN_LOG


@dataclass(frozen=True)
class Stage:
    name: str
    fn: str  # 'module:function', imported only when the stage runs
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]


STAGES = [
    Stage("ingest", "logpulse.ingest:main", (str(C.RAW_DIR),), ("data/processed/host_ip.parquet",)),
    Stage("templates", "logpulse.templates:main", ("data/processed/host_ip.parquet",), ("data/processed/templates.parquet",)),
    Stage("filter", "logpulse.filter:main", ("data/processed/events.parquet",), ("data/processed/events_filtered.parquet",)),
    Stage("features", "logpulse.features:main", ("data/processed/events_filtered.parquet",), ("data/processed/features.parquet",)),
    Stage("detect", "logpulse.detect.ensemble:main", ("data/processed/features.parquet",), ("data/processed/anomalies.parquet",)),
    Stage("findings", "logpulse.findings:main", ("data/processed/anomalies.parquet",), ("data/processed/findings.json",)),
    Stage("correlate", "logpulse.correlate:main", ("data/processed/anomalies.parquet",), ("data/processed/incidents.parquet",)),
    Stage("evidence", "logpulse.evidence_graph:main", ("data/processed/incidents.parquet",), ("data/processed/evidence_graph.json",)),
    Stage("defects", "logpulse.defects:main", ("data/processed/evidence_graph.json",), ("data/processed/defect_suggestions.csv",)),
    Stage("predict", "logpulse.predict:main", ("data/processed/incidents.parquet",), ("data/processed/predictions.parquet",)),
    Stage("recommend", "logpulse.recommend:main", ("data/processed/predictions.parquet",), ("data/processed/recommendations.parquet",)),
    Stage("blackboard", "logpulse.blackboard:main", ("data/processed/recommendations.parquet",), ("data/processed/logpulse.duckdb",)),
    Stage("evaluate", "logpulse.evaluate:main", ("data/processed/logpulse.duckdb",), ("reports/scorecard.md",)),
]
NAMES = [s.name for s in STAGES]


def _mtime(p: str) -> float:
    path = Path(p)
    if path.is_dir():
        return max((f.stat().st_mtime for f in path.rglob("*") if f.is_file()), default=0.0)
    return path.stat().st_mtime if path.exists() else -1.0


def is_fresh(stage: Stage) -> bool:
    outs = [_mtime(o) for o in stage.outputs]
    if min(outs) < 0:
        return False
    return max(outs) >= max(_mtime(i) for i in stage.inputs)


def _log(entry: dict) -> None:
    PROC.mkdir(parents=True, exist_ok=True)
    runs = json.loads(RUN_LOG.read_text(encoding="utf-8")) if RUN_LOG.exists() else []
    runs.append(entry)
    RUN_LOG.write_text(json.dumps(runs, indent=2), encoding="utf-8")


def run(start: str = "ingest", stop: str = "evaluate", force: bool = False, dry_run: bool = False) -> None:
    selected = STAGES[NAMES.index(start): NAMES.index(stop) + 1]
    # The freshness check looks at the filtered outputs; a full-data run writes to
    # data/processed/full/, so it would wrongly skip every stage. Always run it.
    force = force or C.dataset() == "full"
    for st in selected:
        fresh = not force and is_fresh(st)
        if dry_run:
            print(f"{st.name:<11} {'skip (fresh)' if fresh else 'run'}")
            continue
        if fresh:
            print(f"\n=== {st.name} === skipped (outputs newer than inputs)", flush=True)
            _log({"stage": st.name, "status": "skipped", "seconds": 0.0, "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            continue
        print(f"\n=== {st.name} ===", flush=True)
        t0 = time.time()
        try:
            mod, attr = st.fn.split(":")
            getattr(importlib.import_module(mod), attr)()
            status = "ok"
        except Exception as e:  # record, then stop: later stages depend on this one
            _log({"stage": st.name, "status": f"error: {e}", "seconds": round(time.time() - t0, 1),
                  "at": time.strftime("%Y-%m-%dT%H:%M:%S")})
            raise
        _log({"stage": st.name, "status": status, "seconds": round(time.time() - t0, 1),
              "at": time.strftime("%Y-%m-%dT%H:%M:%S")})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="start", default="ingest", choices=NAMES)
    ap.add_argument("--to", dest="stop", default=NAMES[-1], choices=NAMES)
    ap.add_argument("--force", action="store_true", help="run every stage even if its outputs are fresh")
    ap.add_argument("--dry-run", action="store_true", help="print what would run, run nothing")
    args = ap.parse_args()
    sys.argv = sys.argv[:1]  # stages parse their own (default) args
    t0 = time.time()
    run(args.start, args.stop, args.force, args.dry_run)
    print(f"\npipeline done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
