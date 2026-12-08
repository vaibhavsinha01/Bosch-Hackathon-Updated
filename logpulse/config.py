"""Paths shared by every agent.

Downstream agents (features, detectors, findings, dashboard) read the
*filtered* event table written by `filter.py`. Set `LOGPULSE_DATASET=full` to
run them on every parsed event instead (used to show the filter loses nothing).
"""
from __future__ import annotations

import os
from pathlib import Path

PROC = Path("data/processed")
FULL_EVENTS = PROC / "events.parquet"
FILTERED_EVENTS = PROC / "events_filtered.parquet"
DROPPED_COUNTS = PROC / "dropped_counts.parquet"
APPS_MANIFEST = PROC / "apps_manifest.parquet"
FILTER_REPORT = PROC / "filter_report.json"
RUN_LOG = PROC / "run_log.json"
# Raw Spark logs: application_*/container_*.log. Override with LOGPULSE_RAW_DIR.
RAW_DIR = Path(os.environ.get("LOGPULSE_RAW_DIR", "data/raw/spark"))


def dataset() -> str:
    return "full" if os.environ.get("LOGPULSE_DATASET", "filtered") == "full" else "filtered"


def events_path() -> Path:
    return FULL_EVENTS if dataset() == "full" else FILTERED_EVENTS


def out_dir() -> Path:
    """Where features / scores / anomalies / findings.json go. A full-data run
    writes to data/processed/full/ so it never overwrites the main (filtered) run."""
    d = PROC if dataset() == "filtered" else PROC / "full"
    d.mkdir(parents=True, exist_ok=True)
    return d


def report_path() -> Path:
    return Path("reports") / ("day1_findings.md" if dataset() == "filtered" else "day1_findings_full.md")
