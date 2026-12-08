"""Planted-fault test: put faults with known answers into raw Spark logs, run
the unchanged pipeline on them, and measure what the detectors catch on the
full data and on the reduced (filtered) data.

Faults go into copies of *clean* apps (no failure evidence, no alert in the
main run), one fault per app, one executor container per fault, so every
alert can be attributed. Untouched apps and files are symlinks, so the
sandbox costs only the parsed output.

  silent_death       executor log cut at mid-life, no goodbye     (L5 silence)
  latency_spike      broadcast / fetch / Python times x40, INFO   (hidden metrics, L2)
  novel_error_once   one never-seen ERROR + stack trace           (no rule knows it)
  novel_error_burst  8 never-seen ERRORs over 3 minutes
  known_task_oom     "Exception in task" + OutOfMemoryError       (L1 rule, sanity check)
  rare_info_flood    600 lines of a never-seen INFO message, 3 min

Each instance of a novel fault uses a different message, so a planted
message is as rare in the corpus as a real new failure would be.

`python -m logpulse.inject build [--per-type 5] [--seed 11]`
`python -m logpulse.inject run`     # pipeline on the sandbox, filtered + full
`python -m logpulse.inject score`   # reports/injected_faults.md
`python -m logpulse.inject all`
"""
from __future__ import annotations

import argparse
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time
from bisect import bisect_right
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data/raw/spark"
MAIN = ROOT / "data/processed"
SANDBOX = ROOT / "data/inject_sandbox"
REPORT = ROOT / "reports/injected_faults.md"

HEADER = re.compile(r"^(\d{2}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}) [A-Z]+ ")
TS_FMT = "%y/%m/%d %H:%M:%S"
GOODBYE = re.compile(r"disassociated! Shutting down|driver disconnected|Driver commanded a shutdown"
                     r"|Shutdown hook called|RECEIVED SIGNAL|MemoryStore cleared|BlockManager stopped")
METRIC_RX = r"Reading broadcast variable \d+ took \d+ ms|remote fetches in \d+ ms|Times: total = "
LATENCY_FACTOR = 40
TOLERANCE = timedelta(minutes=3)  # an alert up to 3 min after the fault's last line counts

NOVEL_ERRORS = [  # (component, message, exception line)
    ("storage.DiskBlockManager", "Failed to write block shuffle_{a}_{b}_0 to local disk: No space left on device",
     "java.io.IOException: No space left on device"),
    ("executor.Executor", "Checksum mismatch while reading cached partition rdd_{a}_{b} from disk",
     "java.io.IOException: Stream is corrupted"),
    ("python.PythonWorkerFactory", "Python worker for partition {a} exited unexpectedly with code 139",
     "org.apache.spark.SparkException: Python worker exited unexpectedly (crashed)"),
    ("hdfs.DFSClient", "Could not obtain block blk_{a}{b} from any datanode after 3 retries",
     "org.apache.hadoop.hdfs.BlockMissingException: Could not obtain block"),
    ("util.SparkUncaughtExceptionHandler", "Uncaught exception in task launch worker-{a}",
     "java.lang.StackOverflowError"),
    ("executor.Executor", "Kryo serialization buffer overflow while sending result of TID {a}{b}",
     "com.esotericsoftware.kryo.KryoException: Buffer overflow. Available: 0, required: {b}"),
    ("netty.TransportFrameDecoder", "Frame decoding failed: frame length {a}{b} exceeds the maximum",
     "java.lang.IllegalArgumentException: Too large frame"),
    ("shuffle.IndexShuffleBlockResolver", "Index file for shuffle {a} map {b} has the wrong length",
     "java.lang.IllegalStateException: corrupt shuffle index"),
    ("storage.DiskStore", "Local dir became read-only while writing block rdd_{a}_{b}",
     "java.nio.file.ReadOnlyFileSystemException"),
    ("memory.TaskMemoryManager", "Unable to acquire {a} bytes of memory for sorter, got 0",
     "org.apache.spark.memory.SparkOutOfMemoryError: Unable to acquire memory"),
]
FLOOD_INFO = [  # (component, message)
    ("storage.BlockManager", "Retrying replication of block rdd_{a}_{b} to peer {a} (attempt {b})"),
    ("memory.ExecutionMemoryPool", "Task {a} waiting for {b} bytes of execution memory, pool exhausted"),
    ("shuffle.ExternalSorter", "Thread {a} spilling sort data of {b} MB to disk ({a} times so far)"),
    ("executor.HeartbeatSender", "Heartbeat to driver delayed by {a} ms, re-sending in {b} ms"),
    ("storage.DiskStore", "Re-reading block shuffle_{a}_{b}_0 from disk after checksum retry"),
]
TRACE_TAIL = ["\tat org.apache.spark.executor.Executor$TaskRunner.run(Executor.scala:213)",
              "\tat java.util.concurrent.ThreadPoolExecutor.runWorker(ThreadPoolExecutor.java:1142)"]


# ------------------------------------------------------------------ line tools

def timestamps(lines: list[str]) -> list[datetime | None]:
    """Timestamp of every header line; None for continuation lines (traces, stdout)."""
    out = []
    for ln in lines:
        m = HEADER.match(ln)
        out.append(datetime.strptime(m.group(1), TS_FMT) if m else None)
    return out


def _span(ts: list[datetime | None]) -> tuple[datetime, datetime]:
    real = [t for t in ts if t is not None]
    return min(real), max(real)


def _mirror(src: Path, dst: Path) -> None:
    """Copy a folder tree with hard links: no admin rights needed on Windows, and rmtree removes only the links."""
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_dir():
            _mirror(f, dst / f.name)
        else:
            os.link(f, dst / f.name)


def insert(lines: list[str], ts: list[datetime | None], items: list[tuple[datetime, list[str]]]) -> list[str]:
    """Insert each block after the last header event at or before its time,
    and after that event's continuation lines, so no stack trace is split."""
    heads = [i for i, t in enumerate(ts) if t is not None]
    head_ts = [ts[i] for i in heads]  # log lines are in time order
    blocks: dict[int, list[str]] = {}
    for when, block in sorted(items, key=lambda x: x[0]):
        i = heads[max(bisect_right(head_ts, when) - 1, 0)]
        j = i + 1
        while j < len(lines) and ts[j] is None:
            j += 1
        blocks.setdefault(j, []).extend(block)
    out: list[str] = []
    for k, ln in enumerate(lines):
        out.extend(blocks.get(k, []))
        out.append(ln)
    out.extend(blocks.get(len(lines), []))
    return out


def _stamp(t: datetime) -> str:
    return t.strftime(TS_FMT)


def _mid_time(ts: list[datetime | None], rng: random.Random, lo: float = 0.3, hi: float = 0.6) -> datetime:
    start, end = _span(ts)
    return (start + (end - start) * rng.uniform(lo, hi)).replace(microsecond=0)  # logs have 1 s resolution


def _truth(start: datetime, end: datetime, detail: str) -> dict:
    return {"start": start.isoformat(), "end": end.isoformat(), "detail": detail}


# ------------------------------------------------------------------ faults
# Each takes the container's raw lines and returns (new_lines, truth) or None
# when the container is not suitable.

def silent_death(lines, rng, variant):
    ts = timestamps(lines)
    start, end = _span(ts)
    if end - start < timedelta(minutes=6):
        return None
    cut_at = start + (end - start) * 0.5
    cut = next(i for i, t in enumerate(ts) if t is not None and t >= cut_at)
    kept = lines[:cut]
    if any(GOODBYE.search(ln) for ln in kept):
        return None
    last = [t for t in ts[:cut] if t is not None][-1]
    return kept, _truth(last, last, f"log cut at {last:%H:%M:%S}, {len(lines) - cut} lines removed, no goodbye")


def latency_spike(lines, rng, variant, factor=LATENCY_FACTOR):
    ts = timestamps(lines)
    start, end = _span(ts)
    metric = [i for i, ln in enumerate(lines) if ts[i] is not None and re.search(METRIC_RX, ln)
              and start + (end - start) * 0.2 <= ts[i] <= end - (end - start) * 0.2]
    # A real slowdown lasts minutes: every metric line in a 4-minute span, and
    # the lines must cover at least 3 distinct minutes.
    windows, hi = [], 0
    for lo in range(len(metric)):  # two pointers: metric lines within 4 min of each start
        hi = max(hi, lo)
        while hi + 1 < len(metric) and ts[metric[hi + 1]] <= ts[metric[lo]] + timedelta(minutes=4):
            hi += 1
        w = metric[lo:hi + 1]
        if len(w) >= 3 and len({ts[j].replace(second=0) for j in w}) >= 3:
            windows.append(w)
    if not windows:
        return None
    hit = rng.choice(windows)

    def times(m: re.Match) -> str:
        return f"{m.group(1)}{int(m.group(2)) * factor}{m.group(3)}"

    out = list(lines)
    for i in hit:
        s = re.sub(r"(Reading broadcast variable \d+ took )(\d+)( ms)", times, out[i])
        s = re.sub(r"(remote fetches in )(\d+)( ms)", times, s)
        s = re.sub(r"(Times: total = )(-?\d+)(,)", times, s)
        s = re.sub(r"(finish = )(-?\d+)($)", times, s)
        out[i] = s
    return out, _truth(ts[hit[0]], ts[hit[-1]], f"{len(hit)} broadcast/fetch/Python times x{factor}, all INFO")


def _error_block(t: datetime, variant: int, rng: random.Random) -> list[str]:
    comp, msg, exc = NOVEL_ERRORS[variant % len(NOVEL_ERRORS)]
    a, b = rng.randint(2, 60), rng.randint(100, 999)
    return [f"{_stamp(t)} ERROR {comp}: {msg.format(a=a, b=b)}", exc.format(a=a, b=b), *TRACE_TAIL]


def novel_error_once(lines, rng, variant):
    ts = timestamps(lines)
    t = _mid_time(ts, rng)
    block = _error_block(t, variant, rng)
    return insert(lines, ts, [(t, block)]), _truth(t, t, block[0][18:])


def novel_error_burst(lines, rng, variant, n=8, span_s=180):
    ts = timestamps(lines)
    t0 = _mid_time(ts, rng)
    items = [(t0 + timedelta(seconds=span_s * k // (n - 1)), None) for k in range(n)]
    items = [(t, _error_block(t, variant, rng)) for t, _ in items]
    return insert(lines, ts, items), _truth(items[0][0], items[-1][0], f"{n}x " + items[0][1][0][18:])


def known_task_oom(lines, rng, variant):
    ts = timestamps(lines)
    t = _mid_time(ts, rng)
    p, s, tid = rng.randint(0, 40), rng.randint(1, 9), rng.randint(500, 5000)
    block = [f"{_stamp(t)} ERROR executor.Executor: Exception in task {p}.0 in stage {s}.0 (TID {tid})",
             "java.lang.OutOfMemoryError: Java heap space",
             "\tat java.util.Arrays.copyOf(Arrays.java:3236)", *TRACE_TAIL]
    return insert(lines, ts, [(t, block)]), _truth(t, t, block[0][18:])


def rare_info_flood(lines, rng, variant, per_min=200, minutes=3):
    ts = timestamps(lines)
    t0 = _mid_time(ts, rng)
    comp, msg = FLOOD_INFO[variant % len(FLOOD_INFO)]
    n = per_min * minutes
    items = []
    for k in range(n):
        t = t0 + timedelta(seconds=60 * minutes * k // n)
        text = msg.format(a=rng.randint(1, 64), b=rng.randint(100, 99999))
        items.append((t, [f"{_stamp(t)} INFO {comp}: {text}"]))
    return insert(lines, ts, items), _truth(items[0][0], items[-1][0], f"{n}x INFO {comp}: {msg}")


FAULTS = {
    "silent_death": silent_death,
    "latency_spike": latency_spike,
    "novel_error_once": novel_error_once,
    "novel_error_burst": novel_error_burst,
    "known_task_oom": known_task_oom,
    "rare_info_flood": rare_info_flood,
}
EXPECTED = {  # what should catch each one, for the report
    "silent_death": "L5 silence",
    "latency_spike": "L2 stats on broadcast/fetch/Python latency",
    "novel_error_once": "nothing rule-based; L2 on errors/exceptions/rare templates if anything",
    "novel_error_burst": "L2 on errors/exceptions/rare templates (persists 3 min)",
    "known_task_oom": "L1 rule task_fail",
    "rare_info_flood": "L2 on rare templates",
}


# ------------------------------------------------------------------ build

def candidates():
    """Executor containers of clean apps with no alert in either main run."""
    import polars as pl

    manifest = pl.read_parquet(MAIN / "apps_manifest.parquet")
    clean = set(manifest.filter(~pl.col("failure_evidence") & pl.col("kept"))["app_id"])
    for p in (MAIN / "anomalies.parquet", MAIN / "full/anomalies.parquet"):
        if p.exists():
            clean -= set(pl.read_parquet(p).filter(pl.col("is_anomaly"))["app_id"])
    return (
        pl.scan_parquet(MAIN / "events.parquet")
        .filter(pl.col("app_id").is_in(sorted(clean)))
        .group_by("app_id", "container_id")
        .agg(pl.col("is_driver").first(), pl.col("ts").min().alias("t0"), pl.col("ts").max().alias("t1"),
             pl.len().alias("n"), pl.col("content").str.contains(METRIC_RX).sum().alias("n_metric"))
        .filter(~pl.col("is_driver") & (pl.col("n") >= 30)
                & ((pl.col("t1") - pl.col("t0")) >= timedelta(minutes=4)))
        .sort("app_id", "container_id")
        .collect()
    )


def build(per_type: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    cand = candidates()
    apps = sorted(set(cand["app_id"]))
    rng.shuffle(apps)
    by_app = {a: cand.filter(cand["app_id"] == a)["container_id"].to_list() for a in apps}
    print(f"{len(apps)} clean, unalerted apps with a usable executor container")

    used: set[str] = set()
    truth, writes = [], {}
    for fault, fn in FAULTS.items():
        made = 0
        for app in apps:
            if made == per_type:
                break
            if app in used:
                continue
            for cid in rng.sample(by_app[app], len(by_app[app])):
                path = RAW / app / f"{cid}.log"
                lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
                res = fn(lines, random.Random(f"{seed}-{fault}-{made}"), made)
                if res is None:
                    continue
                new_lines, t = res
                writes[(app, cid)] = new_lines
                truth.append({"fault": fault, "app_id": app, "container_id": cid, **t,
                              "lines_before": len(lines), "lines_after": len(new_lines)})
                used.add(app)
                made += 1
                break
        print(f"  {fault}: {made} planted")

    if SANDBOX.exists():
        shutil.rmtree(SANDBOX)
    raw = SANDBOX / "data/raw/spark"
    raw.mkdir(parents=True)
    (SANDBOX / "data/processed").mkdir(parents=True)
    for app_dir in sorted(RAW.glob("application_*")):
        if app_dir.name not in used:
            _mirror(app_dir, raw / app_dir.name)
            continue
        (raw / app_dir.name).mkdir()
        for f in sorted(app_dir.iterdir()):
            key = (app_dir.name, f.stem)
            if key in writes:
                (raw / app_dir.name / f.name).write_text("\n".join(writes[key]) + "\n", encoding="utf-8")
            else:
                os.link(f, raw / app_dir.name / f.name)
    (SANDBOX / "truth.json").write_text(json.dumps({"seed": seed, "per_type": per_type, "faults": truth}, indent=1), encoding="utf-8")
    print(f"sandbox: {SANDBOX} | {len(truth)} faults in {len(used)} apps")
    return truth


# ------------------------------------------------------------------ run

def run() -> None:
    """The unchanged pipeline, with the sandbox as working directory (all of
    its paths are relative), on the reduced data and then on the full data."""
    env = {**os.environ, "PYTHONPATH": str(ROOT), "LOGPULSE_RAW_DIR": str(SANDBOX / "data/raw/spark")}
    t0 = time.time()
    subprocess.run([sys.executable, "-m", "logpulse.pipeline"], cwd=SANDBOX, env=env, check=True)
    subprocess.run([sys.executable, "-m", "logpulse.pipeline", "--from", "features"], cwd=SANDBOX,
                   env={**env, "LOGPULSE_DATASET": "full"}, check=True)
    print(f"sandbox pipeline (filtered + full) done in {time.time() - t0:.0f}s")


# ------------------------------------------------------------------ score

def match(truth: list[dict], alerts) -> list[dict]:
    """An injected fault is caught when its own container has an alert whose
    minute falls between the fault's first minute and its last minute + TOLERANCE."""
    import polars as pl

    out = []
    for f in truth:
        lo = datetime.fromisoformat(f["start"]).replace(second=0)
        hi = datetime.fromisoformat(f["end"]) + TOLERANCE
        own = alerts.filter((pl.col("app_id") == f["app_id"]) & (pl.col("container_id") == f["container_id"]))
        hits = own.filter((pl.col("window") >= lo) & (pl.col("window") <= hi)).sort("window")
        first = hits.row(0, named=True) if hits.height else None
        out.append({
            **f,
            "caught": hits.height > 0,
            "app_alerted": alerts.filter(pl.col("app_id") == f["app_id"]).height > 0,
            "delay_min": ((first["alert_at"] - datetime.fromisoformat(f["end"])).total_seconds() / 60
                          if first else None),
            "severity": first["severity"] if first else None,
            "detectors": " + ".join(first["detectors_fired"]) if first else "",
            "rule_family": first["rule_family"] if first else None,
        })
    return out


def score() -> dict:
    import polars as pl

    spec = json.loads((SANDBOX / "truth.json").read_text(encoding="utf-8"))
    truth = spec["faults"]
    proc = SANDBOX / "data/processed"
    manifest = pl.read_parquet(proc / "apps_manifest.parquet")
    kept = dict(zip(manifest["app_id"], manifest["kept"]))
    clean_apps = set(manifest.filter(~pl.col("failure_evidence"))["app_id"])
    planted = {f["app_id"] for f in truth}

    res: dict[str, list[dict]] = {}
    noise: dict[str, int] = {}
    for name, path in (("full", proc / "full/anomalies.parquet"), ("reduced", proc / "anomalies.parquet")):
        a = pl.read_parquet(path).filter(pl.col("is_anomaly"))
        res[name] = match(truth, a)
        noise[name] = len((set(a["app_id"]) & clean_apps) - planted)

    rows = []
    for full, red in zip(res["full"], res["reduced"]):
        rows.append({**full, "caught_full": full["caught"], "caught_reduced": red["caught"],
                     "kept_by_filter": bool(kept.get(full["app_id"], False))})
    by_type = []
    for fault in FAULTS:
        r = [x for x in rows if x["fault"] == fault]
        if not r:
            continue
        delays = sorted(x["delay_min"] for x in r if x["caught_full"])
        by_type.append({
            "fault": fault, "planted": len(r),
            "caught_full": sum(x["caught_full"] for x in r),
            "caught_reduced": sum(x["caught_reduced"] for x in r),
            "dropped_by_filter": sum(not x["kept_by_filter"] for x in r),
            "median_delay_min": delays[len(delays) // 2] if delays else None,
            "expected": EXPECTED[fault],
        })
    summary = {
        "planted": len(rows),
        "caught_full": sum(x["caught_full"] for x in rows),
        "caught_reduced": sum(x["caught_reduced"] for x in rows),
        "dropped_by_filter": sum(not x["kept_by_filter"] for x in rows),
        # Where the reduction loses a fault the full run caught: rows removed
        # inside a kept app, or the whole app sampled away.
        "lost_by_row_filter": sum(x["caught_full"] and x["kept_by_filter"] and not x["caught_reduced"] for x in rows),
        "lost_by_app_sampling": sum(x["caught_full"] and not x["kept_by_filter"] and not x["caught_reduced"]
                                    for x in rows),
        "unplanted_clean_apps_alerted": noise,
        "by_type": by_type,
        "faults": [{k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in x.items()} for x in rows],
    }
    (SANDBOX / "results.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
    write_report(summary, spec)
    return summary


def _pct(a: int, b: int) -> str:
    return f"{a}/{b} ({100 * a / max(b, 1):.0f}%)"


def write_report(s: dict, spec: dict) -> None:
    L = [
        "# Planted-fault test",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m logpulse.inject all` "
        f"(seed {spec['seed']}, {spec['per_type']} per type)._",
        "",
        "Faults with known answers were written into the **raw logs** of clean apps (no failure evidence, "
        "no alert in the main run), one fault per app, in one executor container. The unchanged pipeline "
        "(parse, templates, filter, features, detectors) then ran on the whole corpus, once on the reduced "
        "(filtered) events and once on all events. A fault counts as caught when its own container has an "
        f"alert between the fault's first minute and {int(TOLERANCE.total_seconds() // 60)} minutes after its "
        "last line.",
        "",
        f"- **Caught on full data: {_pct(s['caught_full'], s['planted'])}**",
        f"- **Caught on reduced data: {_pct(s['caught_reduced'], s['planted'])}**",
        f"- Planted apps the filter's clean-app sampling dropped entirely: {s['dropped_by_filter']} of {s['planted']}",
        f"- Caught on full but lost after reduction: **{s['lost_by_app_sampling']} because the whole app was "
        f"sampled away**, {s['lost_by_row_filter']} because rows were removed from a kept app",
        f"- Clean apps *without* a planted fault that alerted anyway (noise): "
        f"full {s['unplanted_clean_apps_alerted']['full']}, reduced {s['unplanted_clean_apps_alerted']['reduced']}",
        "",
        "| fault | planted | caught (full) | caught (reduced) | dropped by filter | median delay after fault (min) | should be caught by |",
        "|---|---|---|---|---|---|---|",
    ]
    for t in s["by_type"]:
        d = f"{t['median_delay_min']:.1f}" if t["median_delay_min"] is not None else "-"
        L.append(f"| {t['fault']} | {t['planted']} | {t['caught_full']} | {t['caught_reduced']} | "
                 f"{t['dropped_by_filter']} | {d} | {t['expected']} |")
    L += ["", "## Every planted fault", "",
          "| fault | app | container | full | reduced | kept by filter | detectors (full) | what was planted |",
          "|---|---|---|---|---|---|---|---|"]
    for x in s["faults"]:
        L.append(f"| {x['fault']} | {x['app_id'][12:]} | {x['container_id'][-6:]} | "
                 f"{'yes' if x['caught_full'] else '**no**'} | {'yes' if x['caught_reduced'] else '**no**'} | "
                 f"{'yes' if x['kept_by_filter'] else 'no'} | {x['detectors'] or '-'} | {x['detail'][:90]} |")
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"wrote {REPORT}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "run", "score", "all"])
    ap.add_argument("--per-type", type=int, default=5)
    ap.add_argument("--seed", type=int, default=11)
    args = ap.parse_args()
    if args.cmd in ("build", "all"):
        build(args.per_type, args.seed)
    if args.cmd in ("run", "all"):
        run()
    if args.cmd in ("score", "all"):
        s = score()
        print(json.dumps({k: v for k, v in s.items() if k != "faults"}, indent=1, default=str))


if __name__ == "__main__":
    main()
