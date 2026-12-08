"""Defect suggestions per container: what its past alerts point to, and what usually follows.

Uses the alert table (container, host, alert type, time) and the lead-lag edges:
the next likely alert type is the strongest successor of the container's latest alert type.
`python -m logpulse.defects` -> data/processed/defect_suggestions.csv
"""
from __future__ import annotations

from collections import Counter

import polars as pl

from logpulse import config as C

DEFECT = {
    "mem_kill": "container exceeds YARN memory: raise spark.yarn.executor.memoryOverhead",
    "memory_pressure": "memory pressure building: check storage fraction and caching",
    "fetch_fail": "shuffle fetch failures: raise shuffle retries, check the host serving the blocks",
    "conn_err": "executor-driver RPC instability: check network and heartbeat timeouts",
    "exec_lost": "executor lost: check node health and container exit codes",
    "executor_crash": "executor JVM crash: read the stack trace and check heap size",
    "silent_exit": "executor stopped without a goodbye: check for node or container kills",
    "container_exit": "container exited abnormally: check launch and exit codes",
    "task_fail": "task failures: check user code and data skew",
    "rare_template_spike": "unseen error pattern: read the newest log lines",
    "unusual_mix": "unusual message mix: check for a recent configuration or code change",
}


def suggest(alerts: pl.DataFrame, edges: pl.DataFrame) -> pl.DataFrame:
    best_next: dict[str, tuple[str, float]] = {}
    for r in edges.filter(pl.col("edge")).sort("lift", descending=True).iter_rows(named=True):
        best_next.setdefault(r["a"], (r["b"], r["lift"]))
    rows = []
    for (app, ctr), g in alerts.sort("alert_at").group_by(["app_id", "container_id"], maintain_order=True):
        types = g["atype"].to_list()
        dominant = Counter(types).most_common(1)[0][0]
        nxt, lift = best_next.get(types[-1], (None, None))
        rows.append({
            "app_id": app, "container_id": ctr, "host": g["host"][0], "alerts": g.height,
            "high": int((g["severity"] == "High").sum()), "dominant": dominant, "last": types[-1],
            "likely_next": nxt, "lift": lift, "suggested_defect": DEFECT.get(dominant, "unknown"),
            "next_risk": DEFECT.get(nxt, "-") if nxt else "-", "last_alert_at": str(g["alert_at"][-1]),
        })
    return pl.DataFrame(rows).sort(["high", "alerts"], descending=True)


def main() -> None:
    out = C.out_dir()
    df = suggest(pl.read_parquet(out / "alerts_enriched.parquet"), pl.read_parquet(out / "leadlag_edges.parquet"))
    df.write_csv(C.PROC / "defect_suggestions.csv")
    print(f"defect suggestions: {df.height} containers -> {C.PROC / 'defect_suggestions.csv'}")


if __name__ == "__main__":
    main()
