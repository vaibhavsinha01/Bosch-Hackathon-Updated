"""Ingest: walk data/raw/spark/application_*/container_*.log, parse every
container in parallel and write one Parquet file per application.

Each event row carries:
  app_id, container_id, attempt, container_num, is_driver, host, executor_id
plus the parser columns (ts, level, component, content, masked, stacktrace...).

`python -m logpulse.ingest [--limit N] [--workers W]`
"""
from __future__ import annotations

import argparse
import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before numpy: keeps each worker's memory small
os.environ.setdefault("OMP_NUM_THREADS", "1")
import re
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from logpulse import config as C

RAW = C.RAW_DIR
OUT = Path("data/processed/events")

CONTAINER_RE = re.compile(r"container_(\d+)_(\d+)_(\d+)_(\d+)")
EXEC_HOST_RE = r"Starting executor ID (\S+) on host (\S+)"
AKKA_HOST_RE = r"akka\.tcp://\w+@([^:\]]+):\d+"
HOST_IP_RE = r"(mesos-[\w\-]+)/(\d{1,3}(?:\.\d{1,3}){3})"


def parse_app(app_dir: str) -> dict:
    os.environ.setdefault("POLARS_MAX_THREADS", "2")
    import polars as pl

    from logpulse.parse import parse_lines, read_lines

    app_dir = Path(app_dir)
    frames, stats = [], {"app_id": app_dir.name, "lines": 0, "events": 0, "dropped": 0, "containers": 0}
    host_ip: dict[str, str] = {}
    for f in sorted(app_dir.glob("container_*.log")):
        lines = read_lines(f)
        if lines.height == 0:
            continue
        ev = parse_lines(lines, source=f.name)
        m = CONTAINER_RE.search(f.name)
        attempt, num = (int(m.group(3)), int(m.group(4))) if m else (0, 0)

        content = ev["content"]
        exec_hit = content.str.extract_groups(EXEC_HOST_RE).struct.unnest().drop_nulls()
        akka_hit = content.str.extract(AKKA_HOST_RE, 1).drop_nulls()
        executor_id = exec_hit["1"][0] if exec_hit.height else None
        host = exec_hit["2"][0] if exec_hit.height else (akka_hit[0] if akka_hit.len() else None)
        pairs = content.str.extract_groups(HOST_IP_RE).struct.unnest().drop_nulls().unique()
        host_ip.update(zip(pairs["2"].to_list(), pairs["1"].to_list()))

        frames.append(
            ev.with_columns(
                pl.lit(app_dir.name).alias("app_id"),
                pl.lit(f.stem).alias("container_id"),
                pl.lit(attempt, pl.Int16).alias("attempt"),
                pl.lit(num, pl.Int32).alias("container_num"),
                pl.lit(num == 1).alias("is_driver"),
                pl.lit(host, pl.Utf8).alias("host"),
                pl.lit(executor_id if num != 1 else "driver", pl.Utf8).alias("executor_id"),
            )
        )
        stats["lines"] += lines.height
        stats["events"] += ev.height
        stats["dropped"] += lines.height - ev.height - int(ev["trace_lines"].sum())
        stats["containers"] += 1

    if frames:
        df = pl.concat(frames, how="vertical_relaxed").drop("source")
        OUT.mkdir(parents=True, exist_ok=True)
        df.write_parquet(OUT / f"{app_dir.name}.parquet", compression="zstd")
    stats["host_ip"] = host_ip
    return stats


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="only the first N applications (dev mode)")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("LOGPULSE_WORKERS", min(4, max(2, (os.cpu_count() or 4) - 2)))))
    args = ap.parse_args()

    apps = sorted(str(p) for p in RAW.glob("application_*") if p.is_dir())
    if args.limit:
        apps = apps[: args.limit]
    t0, done, totals, host_ip = time.time(), 0, {"lines": 0, "events": 0, "dropped": 0, "containers": 0}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(parse_app, a) for a in apps]):
            s = fut.result()
            host_ip.update(s.pop("host_ip"))
            for k in totals:
                totals[k] += s[k]
            done += 1
            if done % 20 == 0 or done == len(apps):
                print(f"[{done}/{len(apps)}] {totals['lines']:,} lines -> {totals['events']:,} events "
                      f"({time.time() - t0:.0f}s)", flush=True)

    import polars as pl

    pl.DataFrame({"ip": list(host_ip), "host": list(host_ip.values())}).write_parquet(
        Path("data/processed") / "host_ip.parquet"
    )
    print(f"done: {totals} | ip->host pairs: {len(host_ip)} | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
