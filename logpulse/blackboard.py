"""Blackboard: one read-only DuckDB file that holds every agent's output.

The per-minute column `window` is called `minute_start` here (WINDOW is an SQL
keyword).

The advisor (and anyone with a SQL client) queries it; nothing writes to it
except this builder. It is rebuilt into a temporary file and swapped in, so a
reader never sees half a database.

`python -m logpulse.blackboard` -> data/processed/logpulse.duckdb
"""
from __future__ import annotations

import os
import time
from contextlib import contextmanager
from pathlib import Path

import duckdb

from logpulse import config as C

DB_NAME = "logpulse.duckdb"
# table -> (file, columns or "*", what it holds). Columns are listed for the
# big tables to keep the file small; the advisor's prompt is built from this.
TABLES: dict[str, tuple[str, str, str]] = {
    "apps": ("apps_manifest.parquet", "*",
             "one row per application: events, failure_evidence, retried, kept (in the filtered set), weight"),
    "events": ("@events", "line_no, ts, level, component, content, left(stacktrace, 2000) AS stacktrace, app_id, "
               "container_id, attempt, is_driver, host, executor_id, template_id",
               "parsed log lines (filtered set: no-signal INFO templates removed)"),
    "templates": ("templates.parquet", "*", "Drain3 templates: template_id, template, component, n, n_apps, severity"),
    "features": ("scores.parquet",
                 "app_id, container_id, host, executor_id, is_driver, attempt, \"window\", n_events, n_error, n_warn, "
                 "n_bad, n_exceptions, n_rare, tasks_started, tasks_finished, task_s_p50, task_s_p95, mem_used_pct, "
                 "fetch_ms_p95, bcast_ms_p95, py_ms_p95, err_rate, score, is_anomaly, severity, rule_family",
                 "one row per container per minute: counts, hidden metrics (task latency, storage memory %, "
                 "fetch/broadcast/Python latency) and the Day 1 detector score"),
    "alerts": ("alerts_enriched.parquet",
               "incident_id, app_id, container_id, attempt, host, role, \"window\", alert_at, severity, score, atype, "
               "families, detectors_fired, service, dependency, blamed_execs, blamed_hosts, cluster, evidence, "
               "left(stacktrace, 1500) AS stacktrace",
               "every alert window with its type (atype), service, dependency, blamed hosts and evidence lines"),
    "incidents": ("incidents.parquet", "*",
                  "alerts of one app attempt grouped into incidents, with root cause (root_type, scope, target, why), "
                  "ranking (JSON), outcome (followed_by_failure, lead_min)"),
    "leadlag": ("leadlag_edges.parquet", "*", "alert type A -> B: P(B within 5 min | A), base rate, lift, edge"),
    "predictions": ("predictions.parquet",
                    "app_id, attempt, \"window\", t_pred, fail_time, risk5, risk10, tier, reasons, y5, y10, n_bad, "
                    "alert_now, n_active, mem_used_pct, task_s_p95",
                    "out-of-fold failure risk per app attempt per minute (risk10 = P(fail within 10 min)), tier, "
                    "top-3 SHAP reasons"),
    "recommendations": ("recommendations.parquet", "*",
                        "runbook actions per incident: pattern, title, actions, match_strength, risk, confidence, "
                        "eta_min (median recovery in past incidents), eta_n"),
    "mem_forecast": ("mem_forecast.parquet", "*",
                     "executors whose storage memory % rises linearly toward capacity: slope, r2, eta_min"),
}


def db_path() -> Path:
    return C.out_dir() / DB_NAME


def build() -> Path:
    out = C.out_dir()
    final = db_path()
    tmp = final.with_suffix(".tmp.duckdb")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    for name, (file, cols, _) in TABLES.items():
        src = C.events_path() if file == "@events" else out / file
        if not Path(src).exists():
            print(f"  skip {name}: {src} missing")
            continue
        con.execute(f"CREATE TABLE {name} AS SELECT {cols} FROM read_parquet('{src}')")
        # `window` is an SQL keyword: rename it so hand-written queries just work
        if any(c[0] == "window" for c in con.execute(f"DESCRIBE {name}").fetchall()):
            con.execute(f'ALTER TABLE {name} RENAME COLUMN "window" TO minute_start')
    con.close()
    os.replace(tmp, final)
    return final


@contextmanager
def connect():
    """Read-only, no file or network access from SQL, settings locked."""
    con = duckdb.connect(str(db_path()), read_only=True,
                         config={"enable_external_access": False, "lock_configuration": True})
    try:
        yield con
    finally:
        con.close()


def schema_text() -> str:
    """Tables and columns, for the advisor's system prompt."""
    lines = []
    with connect() as con:
        for name, (_, _, what) in TABLES.items():
            try:
                cols = con.execute(f"DESCRIBE {name}").fetchall()
            except duckdb.Error:
                continue
            lines.append(f"- {name}: {what}\n  columns: " + ", ".join(f"{c[0]} {c[1]}" for c in cols))
    return "\n".join(lines)


def main() -> None:
    t0 = time.time()
    p = build()
    with connect() as con:
        sizes = {t: con.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                 for t in TABLES if con.execute(
                     "SELECT count(*) FROM information_schema.tables WHERE table_name = ?", [t]).fetchone()[0]}
    print(f"[{C.dataset()}] blackboard {p} ({p.stat().st_size / 1e6:.0f} MB) | {sizes} | {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
