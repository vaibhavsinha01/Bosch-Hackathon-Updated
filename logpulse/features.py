"""Metrics Agent: events -> one row per (container, 1-minute window).

Counts (volume, levels, failure/lifecycle signals, rare templates) plus the
"hidden metrics" Spark only states in prose: task latency (TID pairing), free
MemoryStore memory (and % of capacity), broadcast / shuffle-fetch / Python
worker latency. Windows with no events inside a container's lifetime are kept
(as zeros) so silence is visible.

`python -m logpulse.features`
"""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from logpulse import config as C
from logpulse import signals as S

PROC = C.PROC
WINDOW = "1m"
KEYS = ["app_id", "container_id"]
STATIC = ["host", "executor_id", "is_driver", "attempt"]


def _flags(fail: dict, life: dict, metric: dict, rare: list[str], cache_miss: list[str]) -> list[pl.Expr]:
    tid = pl.col("template_id")
    exprs = [tid.is_in(ids).alias(f"is_{k}") for k, ids in {**fail, **life, **metric}.items()]
    exprs += [pl.col("stacktrace").str.contains(rx).fill_null(False).alias(f"is_{k}")
              for k, rx in S.STACK_SIGNALS.items()]
    exprs.append(tid.is_in(rare).alias("is_rare"))
    exprs.append(tid.is_in(cache_miss).alias("is_cache_miss"))
    lifecycle = [t for ids in life.values() for t in ids]
    exprs.append((pl.col("level").is_in(["WARN", "ERROR"]) & ~tid.is_in(lifecycle)).alias("is_bad"))
    return exprs


def build(events_path: Path | None = None, dropped_path: Path | None = None) -> pl.DataFrame:
    """`dropped_path`: per-minute counts of rows filter.py removed. Adding them
    back makes n_events / n_templates identical to a run on the full table."""
    events_path = events_path or C.events_path()
    if dropped_path is None and events_path == C.FILTERED_EVENTS and C.DROPPED_COUNTS.exists():
        dropped_path = C.DROPPED_COUNTS
    fail = S.resolve(S.FAILURE_SIGNALS)
    life = S.resolve(S.LIFECYCLE_SIGNALS)
    metric = S.resolve(S.METRIC_SIGNALS)
    rare = S.rare_template_ids()
    cache_miss = S.resolve(S.REDUNDANT_SIGNALS)["partition_compute"]

    ev = (
        pl.scan_parquet(events_path)
        .select(*KEYS, *STATIC, "line_no", "ts", "level", "template_id", "content", "trace_lines", "stacktrace")
        .with_columns(pl.col("ts").dt.truncate(WINDOW).alias("window"))
        .with_columns(_flags(fail, life, metric, rare, cache_miss))
    )

    # ---- counts per window
    counts = ev.group_by(*KEYS, "window").agg(
        pl.len().alias("n_events"),
        (pl.col("level") == "ERROR").sum().alias("n_error"),
        (pl.col("level") == "WARN").sum().alias("n_warn"),
        pl.col("is_bad").sum().alias("n_bad"),
        (pl.col("trace_lines") > 0).sum().alias("n_exceptions"),
        pl.col("template_id").n_unique().alias("n_templates"),
        pl.col("is_rare").sum().alias("n_rare"),
        *[pl.col(f"is_{k}").sum().alias(f"n_{k}") for k in fail],
        *[pl.col(f"is_{k}").sum().alias(f"n_{k}") for k in life],
        *[pl.col(f"is_{k}").sum().alias(f"n_{k}") for k in S.STACK_SIGNALS],
        pl.col("is_cache_miss").sum().alias("n_cache_miss"),
        pl.col("is_task_start").sum().alias("tasks_started"),
        pl.col("is_task_finish").sum().alias("tasks_finished"),
    )

    # ---- task latency: pair Running/Finished by TID inside a container
    tid = pl.col("content").str.extract(S.EXTRACT["tid"], 1).cast(pl.Int64)
    starts = ev.filter(pl.col("is_task_start")).select(*KEYS, tid.alias("tid"), pl.col("ts").alias("t0"))
    ends = ev.filter(pl.col("is_task_finish")).select(*KEYS, tid.alias("tid"), "ts", "window")
    task = (
        ends.join(starts, on=[*KEYS, "tid"], how="inner")
        .with_columns(((pl.col("ts") - pl.col("t0")).dt.total_milliseconds() / 1000).alias("task_s"))
        .group_by(*KEYS, "window")
        .agg(
            pl.col("task_s").median().alias("task_s_p50"),
            pl.col("task_s").quantile(0.95).alias("task_s_p95"),
            pl.col("task_s").max().alias("task_s_max"),
        )
    )

    # ---- memory: used MemoryStore MB as % of capacity
    cap = (
        ev.filter(pl.col("is_mem_cap"))
        .with_columns(pl.col("content").str.extract_groups(S.EXTRACT["cap"]).alias("g"))
        .group_by(KEYS)
        .agg(S.to_mb(pl.col("g").struct.field("1"), pl.col("g").struct.field("2")).first().alias("mem_cap_mb"))
    )
    g = pl.col("g").struct
    readings = (
        ev.filter(pl.col("is_mem_store"))
        .with_columns(pl.col("content").str.extract_groups(S.EXTRACT["mem"]).alias("g"))
        .select(*KEYS, "window", "line_no",
                S.to_mb(g.field("1"), g.field("2")).alias("size_mb"),
                S.to_mb(g.field("3"), g.field("4")).alias("field_mb"))
    )
    # The first block stored into an empty store: used == its size; real free == capacity - size.
    semantics = readings.sort("line_no").group_by(KEYS).agg(
        ((pl.col("field_mb").first() - pl.col("size_mb").first()).abs()
         <= 0.02 * pl.col("size_mb").first() + 0.01).alias("field_is_used")
    )
    mem = (
        readings.join(semantics, on=KEYS).join(cap, on=KEYS, how="left")
        .with_columns(
            pl.when(pl.col("field_is_used")).then(pl.col("field_mb"))
            .otherwise(pl.col("mem_cap_mb") - pl.col("field_mb")).alias("used_mb")
        )
        .group_by(*KEYS, "window")
        .agg(pl.col("used_mb").max().alias("mem_used_mb"))
    )

    # ---- latencies stated in ms
    def ms(flag: str, name: str, rx: str) -> pl.LazyFrame:
        val = pl.coalesce(pl.col("content").str.extract(rx, 1), pl.col("content").str.extract(rx, 2))
        return (
            ev.filter(pl.col(flag))
            .select(*KEYS, "window", val.cast(pl.Float64).alias("v"))
            .group_by(*KEYS, "window")
            .agg(pl.col("v").quantile(0.95).alias(name))
        )

    bcast = ms("is_bcast_read", "bcast_ms_p95", S.EXTRACT["ms"])
    fetch = ms("is_fetch_ms", "fetch_ms_p95", S.EXTRACT["ms"])
    py = (
        ev.filter(pl.col("is_py_times"))
        .select(*KEYS, "window", pl.col("content").str.extract(S.EXTRACT["py_total"], 1).cast(pl.Float64).alias("v"))
        .group_by(*KEYS, "window")
        .agg(pl.col("v").quantile(0.95).alias("py_ms_p95"))
    )

    # ---- full minute grid per container (silence = zero rows)
    static = ev.group_by(KEYS).agg(
        *[pl.col(c).drop_nulls().first().alias(c) for c in STATIC],
        pl.col("window").min().alias("w0"),
        pl.col("window").max().alias("w1"),
    )
    if dropped_path is not None:  # a container's first/last minute may hold only dropped rows
        span = pl.scan_parquet(dropped_path).group_by(KEYS).agg(
            pl.col("window").min().alias("d0"), pl.col("window").max().alias("d1"))
        static = static.join(span, on=KEYS, how="left").with_columns(
            pl.min_horizontal("w0", "d0").alias("w0"), pl.max_horizontal("w1", "d1").alias("w1")
        ).drop("d0", "d1")
    grid = (
        static.with_columns(pl.datetime_ranges("w0", "w1", WINDOW).alias("window"))
        .explode("window")
        .drop("w1")
    )

    feats = (
        grid.join(counts, on=[*KEYS, "window"], how="left")
        .join(task, on=[*KEYS, "window"], how="left")
        .join(mem, on=[*KEYS, "window"], how="left")
        .join(cap, on=KEYS, how="left")
        .join(bcast, on=[*KEYS, "window"], how="left")
        .join(fetch, on=[*KEYS, "window"], how="left")
        .join(py, on=[*KEYS, "window"], how="left")
        .collect()
    )

    if dropped_path is not None:
        feats = feats.join(pl.read_parquet(dropped_path), on=[*KEYS, "window"], how="left")
    count_cols = [c for c in feats.columns if c.startswith("n_") or c.startswith("tasks_")]
    feats = feats.with_columns(pl.col(count_cols).fill_null(0))
    dcols = [c for c in feats.columns if c.startswith("n_drop_")]
    if dcols:
        feats = feats.with_columns(
            (pl.col("n_events") + pl.sum_horizontal(dcols)).alias("n_events"),
            (pl.col("n_templates") + pl.sum_horizontal([(pl.col(c) > 0).cast(pl.UInt32) for c in dcols]))
            .alias("n_templates"),
            (pl.col("n_cache_miss") + pl.col("n_drop_partition_compute")).alias("n_cache_miss"),
        ).drop(dcols)
    feats = (
        feats
        .sort(*KEYS, "window")
        .with_columns(
            # memory state persists between readings
            pl.col("mem_used_mb").forward_fill().over(KEYS),
            ((pl.col("window") - pl.col("w0")).dt.total_minutes()).alias("minute"),
            (pl.col("n_events") == 0).alias("silent"),
        )
        .with_columns(
            (pl.col("mem_used_mb") / pl.col("mem_cap_mb")).clip(0, 1).alias("mem_used_pct"),
            (pl.col("n_bad") / pl.col("n_events").clip(lower_bound=1)).alias("err_rate"),
            (pl.col("tasks_started").cum_sum() - pl.col("tasks_finished").cum_sum()).over(KEYS).alias("inflight"),
        )
        .drop("w0")
    )
    # silence streak: run length of consecutive silent windows
    run_id = (pl.col("silent") != pl.col("silent").shift(1)).fill_null(True).cum_sum().over(KEYS)
    feats = feats.with_columns(run_id.alias("_run")).with_columns(
        pl.when(pl.col("silent")).then(pl.int_range(1, pl.len() + 1).over([*KEYS, "_run"])).otherwise(0)
        .alias("silence_min")
    ).drop("_run")
    return feats


def main() -> None:
    t0 = time.time()
    feats = build()
    feats.write_parquet(C.out_dir() / "features.parquet")
    print(f"[{C.dataset()}] features: {feats.shape[0]:,} container-minutes x {feats.shape[1]} cols "
          f"| containers={feats['container_id'].n_unique()} | {time.time() - t0:.0f}s")
    cover = {c: f"{feats[c].is_not_null().mean():.0%}" for c in
             ["task_s_p95", "mem_used_pct", "bcast_ms_p95", "fetch_ms_p95", "py_ms_p95"]}
    print("metric coverage (share of windows with a value):", cover)


if __name__ == "__main__":
    main()
