"""One place that says what each Spark template *means*.

Signals are regexes over template text, resolved to template-id sets against
`templates.parquet`. Features, detectors and (Day 2) labels all use these, so
the meaning of "a failure" is defined once.
"""
from __future__ import annotations

import re
from functools import lru_cache
from pathlib import Path

import polars as pl

TEMPLATES = Path("data/processed/templates.parquet")

# Real trouble. Each maps to a failure family used for root cause and runbooks.
FAILURE_SIGNALS: dict[str, str] = {
    "mem_kill": r"Container killed by YARN for exceeding memory limits",
    "exec_lost": r"ExecutorLostFailure|^Lost executor|Marking as slave lost",
    "fetch_fail": (r"FetchFailed|Missing an output location for shuffle|Exception while beginning fetch"
                   r"|Failed to get block\(s\)|Failed while starting block fetches|Failed to fetch remote block"),
    "task_fail": r"^Exception in task|^Lost task (?!.*TaskKilled \(killed intentionally\))",
    "conn_err": (r"Exception in connection from|Still have <NUM> requests outstanding|Failed to send RPC"
                 r"|Error sending message|Error while invoking RpcHandler|Connection refused"),
    "driver_unreachable": r"Failed to connect to driver",
    "app_failed": (r"Final app status: FAILED|Unregistering ApplicationMaster with FAILED"
                   r"|Max number of executor failures|User application exited with status <NUM>"),
    "stage_fail": r"Resubmitting|as failed due to a fetch failure|failed in <NUM> s|^Job <NUM> failed",
    # Driver-side record of an executor JVM exiting badly (exit 1, 52 = Spark OOM,
    # 143 = SIGTERM kill). Exit -100 ("Container expired since it was unused") is normal.
    "container_exit": r"^Container marked as failed: .*Diagnostics: (Exception from container-launch|Container killed on request)",
}

# Signals that only show in the attached stack trace, not in a template.
STACK_SIGNALS: dict[str, str] = {
    # An executor JVM died (UndeclaredThrowableException, cannot reach the driver).
    # Rare (about 19 apps): a real failure, used as an L1 rule family.
    "executor_crash": r'Exception in thread "main"',
    # The driver could not start an executor ("This token is expired ... System
    # times on machines may be out of sync"). Chronic: about 100 of 194 apps, mostly
    # apps that succeed, so it is counted and reported as cluster health (clock skew),
    # never alerted on by itself.
    "launch_fail": r'Exception in thread "ContainerLauncher',
}
STACK_FAILURES = ["executor_crash"]

# INFO templates that repeat once per task or per cached block and carry no
# metric and no failure meaning. filter.py drops these rows but keeps their
# per-minute counts, so volume features stay exact.
REDUNDANT_SIGNALS: dict[str, str] = {
    "task_assigned": r"^Got assigned task <NUM>$",  # 1:1 duplicate of "Running task ... (TID n)"
    "block_local": r"^Found block <BLOCK> locally$",  # cache hit
    "committer_version": r"^File Output Committer Algorithm version is",  # config echo, once per task
    "task_committed": r"^attempt_<NUM>_<NUM>_m_<NUM>_<NUM>: Committed$",  # HDFS output commit
    "output_saved": r"^Saved output of task",  # HDFS output commit
    "partition_compute": r"^Partition <BLOCK> not found, computing it$",  # cache miss (count kept)
    "rdd_removed": r"^Removing RDD <NUM>$",  # cleanup chatter
}

# Look scary, are normal: how Spark 1.x executors exit when the app ends.
LIFECYCLE_SIGNALS: dict[str, str] = {
    "driver_exit": r"disassociated! Shutting down|driver disconnected|Driver commanded a shutdown",
    "shutdown": r"^Shutdown hook called|^RECEIVED SIGNAL|MemoryStore cleared|BlockManager stopped",
    "startup": r"^Registered signal handlers|^Starting executor ID|Successfully registered with driver",
}

# Templates whose parameters carry performance metrics.
METRIC_SIGNALS: dict[str, str] = {
    "task_start": r"^Running task <NUM> in stage <NUM> \(TID <NUM>\)",
    "task_finish": r"^Finished task <NUM> in stage <NUM> \(TID <NUM>\)\. <NUM> bytes result sent",
    "mem_store": r"stored as (values|bytes) in memory \(estimated size <SIZE>, free <SIZE>\)",
    "mem_cap": r"^MemoryStore started with capacity",
    "bcast_read": r"^Reading broadcast variable <NUM> took <NUM> ms",
    "fetch_ms": r"remote fetches in <NUM> ms",
    "py_times": r"^Times: total = ",
    "spill": r"spilling in-memory map",
}

# Regexes that pull numbers out of the *raw* content of those templates.
EXTRACT = {
    "tid": r"\(TID (\d+)\)",
    # Spark 1.4 logs real free memory here; Spark 1.6 logs cumulative *used*
    # storage memory in the "free" field (features.py detects which per container).
    "mem": r"estimated size ([\d.]+) (B|KB|MB|GB), free ([\d.]+) (B|KB|MB|GB)\)",
    "cap": r"capacity ([\d.]+) (B|KB|MB|GB)",
    "ms": r"took (\d+) ms|in (\d+) ms",
    "py_total": r"total = (-?\d+)",
}

UNIT_MB = {"B": 1 / 1024**2, "KB": 1 / 1024, "MB": 1.0, "GB": 1024.0}


@lru_cache(maxsize=1)
def _templates() -> pl.DataFrame:
    return pl.read_parquet(TEMPLATES).select("template_id", "template", "n", "n_apps", "severity")


def template_ids(pattern: str) -> list[str]:
    """Python `re` (not polars) so signals may use look-ahead; only ~500 templates."""
    rx = re.compile(pattern)
    t = _templates()
    return [tid for tid, text in zip(t["template_id"], t["template"]) if rx.search(text)]


def resolve(signals: dict[str, str]) -> dict[str, list[str]]:
    return {name: template_ids(rx) for name, rx in signals.items()}


def rare_template_ids(max_apps: int = 2, max_count: int = 20) -> list[str]:
    t = _templates()
    return t.filter((pl.col("n_apps") <= max_apps) | (pl.col("n") <= max_count))["template_id"].to_list()


def to_mb(value: pl.Expr, unit: pl.Expr) -> pl.Expr:
    return value.cast(pl.Float64) * unit.replace_strict(UNIT_MB, default=1.0, return_dtype=pl.Float64)
