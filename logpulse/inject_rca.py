"""Planted root-cause test: does the Correlation Agent blame the right thing?

Roadmap 6B: "Multiple service errors, one root cause: fail one host, so every
executor on it errors in a cascade." Two scenarios with known answers go into
the raw logs of clean apps (no failure evidence, no alert in the main run):

  host_cascade     every executor on one host (2-4 of them) throws an I/O error
                   and dies without a goodbye, 15 s apart; the driver logs
                   "Lost executor N on <host>" for each. Executors on other
                   hosts are untouched.          -> expected: scope host, that host
  resource_exhaustion  an attacker drives one host into the ground: for 6 minutes every
                   executor on it gets a rising burst of failed shuffle fetches, then
                   they all die. The attack is the slow version of host_cascade.
                                                 -> expected: scope host, that host
  single_executor  the same failure on ONE executor of a multi-executor app
                   (a control: a lone failure must not be blamed on its host)
                                                 -> expected: scope executor, that container

The unchanged pipeline (parse -> ... -> correlate) runs on a sandbox copy;
untouched files are symlinks. The planted lines are failure templates, so the
filter keeps the planted apps, and the main (filtered) configuration is tested.

`python -m logpulse.inject_rca all [--per-type 5] [--seed 21]` -> reports/injected_root_cause.md
"""
from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import subprocess
import sys
import time
from datetime import datetime, timedelta
from pathlib import Path

from logpulse.inject import MAIN, RAW, ROOT, _mirror, _stamp, insert, timestamps

SANDBOX = ROOT / "data/inject_rca_sandbox"
REPORT = ROOT / "reports/injected_root_cause.md"
GAP_S = 15  # seconds between the executors of a cascade
ATTACK_MIN = 6  # length of the resource_exhaustion attack before the executors die
IO_TRACE = ["java.io.IOException: Input/output error",
            "\tat java.io.FileOutputStream.writeBytes(Native Method)",
            "\tat org.apache.spark.storage.DiskBlockObjectWriter.write(DiskBlockObjectWriter.scala:181)",
            "\tat org.apache.spark.executor.Executor$TaskRunner.run(Executor.scala:213)"]


def candidates():
    """Clean, unalerted apps: driver + executors with host, executor id, lifetime."""
    import polars as pl

    manifest = pl.read_parquet(MAIN / "apps_manifest.parquet")
    clean = set(manifest.filter(~pl.col("failure_evidence"))["app_id"])
    for p in (MAIN / "anomalies.parquet", MAIN / "full/anomalies.parquet"):
        if p.exists():
            clean -= set(pl.read_parquet(p).filter(pl.col("is_anomaly"))["app_id"])
    return (
        pl.scan_parquet(MAIN / "events.parquet")
        .filter(pl.col("app_id").is_in(sorted(clean)) & (pl.col("attempt") == 1))
        .group_by("app_id", "container_id")
        .agg(pl.col("is_driver").first(), pl.col("host").drop_nulls().first(),
             pl.col("executor_id").drop_nulls().first(), pl.col("ts").min().alias("t0"),
             pl.col("ts").max().alias("t1"), pl.len().alias("n"))
        .sort("app_id", "container_id")
        .collect()
    )


def _executor_lines(lines, t: datetime, rng: random.Random) -> tuple[list[str], dict]:
    """I/O error in a task at t, then the log stops 20 s later with no goodbye."""
    ts = timestamps(lines)
    p, s, tid = rng.randint(0, 60), rng.randint(1, 8), rng.randint(2000, 9000)
    block = [f"{_stamp(t)} ERROR executor.Executor: Exception in task {p}.0 in stage {s}.0 (TID {tid})", *IO_TRACE]
    out = insert(lines, ts, [(t, block)])
    cut = t + timedelta(seconds=20)
    ts2 = timestamps(out)
    keep, last_head = [], None
    for ln, tt in zip(out, ts2):
        if tt is not None:
            last_head = tt
        if last_head is not None and last_head > cut:
            break
        keep.append(ln)
    return keep, {"p": p, "s": s, "tid": tid, "removed": len(out) - len(keep)}


def _driver_lines(cid: str, eid: str, host: str, t: datetime, info: dict) -> list[str]:
    reason = f"Container marked as failed: {cid} on host: {host}. Exit status: 1. Diagnostics: Exception from container-launch."
    return [
        f"{_stamp(t)} ERROR YarnClusterScheduler: Lost executor {eid} on {host}: {reason}",
        f"{_stamp(t)} WARN TaskSetManager: Lost task {info['p']}.0 in stage {info['s']}.0 (TID {info['tid']}, {host}): "
        f"ExecutorLostFailure (executor {eid} exited caused by one of the running tasks) Reason: {reason}",
    ]


def _ramp_lines(lines, t: datetime) -> list[str]:
    """Attack phase: each minute for ATTACK_MIN minutes, twice as many failed shuffle fetches as the minute before."""
    ts = timestamps(lines)
    items = []
    for m in range(ATTACK_MIN):
        at = t + timedelta(minutes=m)
        n = 2 * (m + 1)
        block = [f"{_stamp(at + timedelta(seconds=k))} ERROR storage.ShuffleBlockFetcherIterator: Exception while "
                 f"beginning fetch of 2 outstanding blocks (after 3 retries)" for k in range(min(n, 50))]
        items.append((at, block))
    return insert(lines, ts, items)


def plan(per_type: int, seed: int) -> list[dict]:
    import polars as pl

    rng = random.Random(seed)
    c = candidates()
    apps = sorted(set(c["app_id"]))
    rng.shuffle(apps)
    out, used = [], set()
    for scenario in ("host_cascade", "single_executor", "resource_exhaustion"):
        made = 0
        for app in apps:
            if made == per_type or app in used:
                continue
            g = c.filter(pl.col("app_id") == app)
            drv = g.filter("is_driver")
            ex = g.filter(~pl.col("is_driver") & pl.col("host").is_not_null() & pl.col("executor_id").is_not_null()
                          & (pl.col("n") >= 30) & ((pl.col("t1") - pl.col("t0")) >= timedelta(minutes=4)))
            if drv.height != 1 or ex.height < 3:
                continue
            by_host = ex.group_by("host").agg(pl.len().alias("k")).sort("k", descending=True)
            if scenario in ("host_cascade", "resource_exhaustion"):
                hosts = by_host.filter(pl.col("k") >= 2)["host"].to_list()
                if not hosts or by_host.height < 2:
                    continue
                host = hosts[0]
                victims = ex.filter(pl.col("host") == host).head(4)
            else:
                if by_host.height < 2:
                    continue
                victims = ex.sample(1, seed=seed + made)
                host = victims["host"][0]
            # plant inside every victim's life, with >= 5 min of driver logging after it
            lo = victims["t0"].max() + timedelta(minutes=1)
            tail = timedelta(minutes=ATTACK_MIN) if scenario == "resource_exhaustion" else timedelta(0)
            hi = min(victims["t1"].min() - tail, drv["t1"][0] - timedelta(minutes=5) - tail)
            if hi <= lo:
                continue
            t = (lo + (hi - lo) * rng.uniform(0.2, 0.6)).replace(microsecond=0)
            out.append({"scenario": scenario, "app_id": app, "host": host, "t": t.isoformat(),
                        "driver": drv["container_id"][0],
                        "victims": [{"container_id": r["container_id"], "executor_id": r["executor_id"]}
                                    for r in victims.iter_rows(named=True)],
                        "expected_scope": "executor" if scenario == "single_executor" else "host",
                        "expected_target": victims["container_id"][0] if scenario == "single_executor" else host})
            used.add(app)
            made += 1
        print(f"  {scenario}: {made} planned")
    return out


def build(per_type: int, seed: int) -> list[dict]:
    truth = plan(per_type, seed)
    writes: dict[tuple[str, str], list[str]] = {}
    for f in truth:
        t0 = datetime.fromisoformat(f["t"])
        drv_items = []
        for i, v in enumerate(f["victims"]):
            t = t0 + timedelta(seconds=GAP_S * i)
            path = RAW / f["app_id"] / f"{v['container_id']}.log"
            lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
            rng = random.Random(f"{seed}-{f['app_id']}-{i}")
            death = t
            if f["scenario"] == "resource_exhaustion":
                lines = _ramp_lines(lines, t)
                death = t + timedelta(minutes=ATTACK_MIN)
            new, info = _executor_lines(lines, death, rng)
            writes[(f["app_id"], v["container_id"])] = new
            v["removed_lines"] = info["removed"]
            drv_items.append((death + timedelta(seconds=25), _driver_lines(v["container_id"], v["executor_id"], f["host"],
                                                                           death + timedelta(seconds=25), info)))
        dpath = RAW / f["app_id"] / f"{f['driver']}.log"
        dlines = dpath.read_text(encoding="utf-8", errors="replace").splitlines()
        writes[(f["app_id"], f["driver"])] = insert(dlines, timestamps(dlines), drv_items)

    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    raw = SANDBOX / "data/raw/spark"
    raw.mkdir(parents=True)
    (SANDBOX / "data/processed").mkdir(parents=True)
    planted = {a for a, _ in writes}
    for app_dir in sorted(RAW.glob("application_*")):
        if app_dir.name not in planted:
            _mirror(app_dir, raw / app_dir.name)
            continue
        (raw / app_dir.name).mkdir()
        for f in sorted(app_dir.iterdir()):
            key = (app_dir.name, f.stem)
            if key in writes:
                (raw / app_dir.name / f.name).write_text("\n".join(writes[key]) + "\n", encoding="utf-8")
            else:
                os.link(f, raw / app_dir.name / f.name)
    (SANDBOX / "truth.json").write_text(json.dumps({"seed": seed, "per_type": per_type, "plants": truth}, indent=1), encoding="utf-8")
    print(f"sandbox: {SANDBOX} | {len(truth)} plants in {len(planted)} apps")
    return truth


def run() -> None:
    env = {**os.environ, "PYTHONPATH": str(ROOT), "LOGPULSE_RAW_DIR": str(SANDBOX / "data/raw/spark")}
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "logpulse.pipeline", "--to", "correlate"], cwd=SANDBOX, env=env, check=True)
    print(f"sandbox pipeline done in {time.time() - t0:.0f}s")


def score() -> dict:
    import polars as pl

    spec = json.loads((SANDBOX / "truth.json").read_text(encoding="utf-8"))
    inc = pl.read_parquet(SANDBOX / "data/processed/incidents.parquet")
    manifest = pl.read_parquet(SANDBOX / "data/processed/apps_manifest.parquet")
    kept = dict(zip(manifest["app_id"], manifest["kept"]))
    rows = []
    for f in spec["plants"]:
        t = datetime.fromisoformat(f["t"])
        hit = (inc.filter((pl.col("app_id") == f["app_id"]) & (pl.col("start") <= t + timedelta(minutes=4))
                          & (pl.col("end") >= t - timedelta(minutes=1))).sort("start"))
        first = hit.row(0, named=True) if hit.height else None
        rows.append({
            "scenario": f["scenario"], "app_id": f["app_id"], "host": f["host"], "t": f["t"],
            "victims": len(f["victims"]), "kept_by_filter": bool(kept.get(f["app_id"], False)),
            "expected": f"{f['expected_scope']}: {f['expected_target']}",
            "detected": first is not None,
            "got": f"{first['scope']}: {first['target']}" if first else "-",
            "root_type": first["root_type"] if first else None,
            "why": first["why"] if first else None,
            "scope_ok": bool(first and first["scope"] == f["expected_scope"]),
            "correct": bool(first and first["scope"] == f["expected_scope"] and first["target"] == f["expected_target"]),
        })
    by = {}
    for sc in ("host_cascade", "single_executor", "resource_exhaustion"):
        r = [x for x in rows if x["scenario"] == sc]
        by[sc] = {"planted": len(r), "detected": sum(x["detected"] for x in r),
                  "scope_correct": sum(x["scope_ok"] for x in r), "top1_correct": sum(x["correct"] for x in r)}
    n = len(rows)
    summary = {"planted": n, "top1_correct": sum(x["correct"] for x in rows),
               "top1_accuracy": sum(x["correct"] for x in rows) / n if n else None, "by_scenario": by, "plants": rows}
    (SANDBOX / "results.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    write_report(summary, spec)
    return summary


def write_report(s: dict, spec: dict) -> None:
    lines = [
        "# Planted root-cause test",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m logpulse.inject_rca all` "
        f"(seed {spec['seed']}, {spec['per_type']} per scenario)._",
        "",
        "Known causes were written into the **raw logs** of clean apps; the unchanged pipeline (parse → templates → "
        "filter → features → detectors → correlation) ran on the sandbox, on the filtered data. A plant is correct "
        "when the first incident overlapping it names the expected scope **and** target.",
        "",
        f"- **Root-cause top-1 accuracy: {s['top1_correct']}/{s['planted']}"
        + (f" ({s['top1_accuracy']:.0%})**" if s["planted"] else "**"),
        "",
        "| scenario | planted | incident found | scope right | scope and target right |",
        "|---|---|---|---|---|",
    ]
    for sc, b in s["by_scenario"].items():
        lines.append(f"| {sc} | {b['planted']} | {b['detected']} | {b['scope_correct']} | {b['top1_correct']} |")
    lines += ["", "## Every plant", "", "| scenario | app | victims | expected | got | root type | why |", "|---|---|---|---|---|---|---|"]
    for x in s["plants"]:
        mark = "" if x["correct"] else "**"
        lines.append(f"| {x['scenario']} | {x['app_id'].replace('application_', '')} | {x['victims']} | "
                     f"{x['expected']} | {mark}{x['got']}{mark} | {x['root_type'] or '-'} | {x['why'] or '-'} |")
    REPORT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {REPORT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score", "all"])
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--seed", type=int, default=21)
    a = ap.parse_args()
    if a.cmd in ("build", "all"):
        build(a.per_type, a.seed)
    if a.cmd in ("run", "all"):
        run()
    if a.cmd in ("score", "all"):
        s = score()
        print(json.dumps({k: v for k, v in s.items() if k != "plants"}, indent=1))


if __name__ == "__main__":
    main()
