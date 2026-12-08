"""L5 silence: an executor that stops logging without saying goodbye while its
application attempt keeps running.

That is how a killed JVM, a lost machine or lost logs look (loghub notes that 3
machines were repaired and some logs were lost). A normal executor always logs
a lifecycle goodbye (`Driver commanded a shutdown`, `RECEIVED SIGNAL`,
`Shutdown hook called`, ...) before its log ends.

Rules
- Executors only. The driver's own end is the application's end; using it
  would leak the YARN-retry label we validate against.
- The attempt must keep logging for >= GRACE_MIN minutes after the executor's
  last line, so executors that die *with* their attempt don't count.
- The alert can only be raised once the grace period has passed, so
  `alert_at` = end of the executor's last minute + GRACE_MIN.

Mid-life silence is not used: idle executors are legitimately silent between
stages, and in-flight task counts drift (killed tasks never log `Finished`),
so "silent with tasks in flight" fired on 4,180 windows in 18 apps.
"""
from __future__ import annotations

import polars as pl

KEYS = ["app_id", "container_id"]
GRACE_MIN = 2


def silent_exits(f: pl.DataFrame) -> pl.DataFrame:
    """One row per executor that went silent: KEYS, window (its last active minute), gap_min."""
    active = f.filter(pl.col("n_events") > 0)
    per = active.group_by(KEYS).agg(
        pl.col("window").max().alias("window"),
        (pl.col("n_driver_exit") + pl.col("n_shutdown")).sum().alias("goodbyes"),
        pl.col("is_driver").first(),
        pl.col("attempt").first(),
    )
    att = active.group_by("app_id", "attempt").agg(pl.col("window").max().alias("attempt_end"))
    return (
        per.join(att, on=["app_id", "attempt"])
        .with_columns(((pl.col("attempt_end") - pl.col("window")).dt.total_minutes()).alias("gap_min"))
        .filter(~pl.col("is_driver").fill_null(False) & (pl.col("goodbyes") == 0) & (pl.col("gap_min") >= GRACE_MIN))
        .select(*KEYS, "window", "gap_min")
    )


def score(f: pl.DataFrame) -> pl.DataFrame:
    hits = silent_exits(f).with_columns(pl.lit(True).alias("silence_hit"))
    return (
        f.join(hits, on=[*KEYS, "window"], how="left")
        .with_columns(pl.col("silence_hit").fill_null(False))
        .rename({"gap_min": "silence_gap_min"})
    )
