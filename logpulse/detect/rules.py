"""L1 rules: known failure templates. High precision; also the Day 2 labels."""
from __future__ import annotations

import polars as pl

# Weight = how sure we are this family means real damage.
FAMILY_WEIGHT = {
    "app_failed": 1.0,
    "mem_kill": 1.0,
    "driver_unreachable": 0.9,
    "exec_lost": 0.9,
    "executor_crash": 0.8,  # stack trace: Exception in thread "main" (executor JVM died)
    "container_exit": 0.8,  # YARN: container failed with exit 1 / 52 (OOM) / 143 (killed)
    "fetch_fail": 0.7,
    "stage_fail": 0.6,
    "task_fail": 0.6,
    "conn_err": 0.4,
}


def score(f: pl.DataFrame) -> pl.DataFrame:
    hits = [pl.when(pl.col(f"n_{k}") > 0).then(pl.lit(w)).otherwise(0.0) for k, w in FAMILY_WEIGHT.items()]
    names = list(FAMILY_WEIGHT)
    return f.with_columns(
        pl.max_horizontal(hits).alias("rule_score"),
        # the heaviest family present in the window
        pl.concat_list([pl.when(pl.col(f"n_{k}") > 0).then(pl.lit(k)) for k in names])
        .list.drop_nulls().list.first().alias("rule_family"),
    ).with_columns((pl.col("rule_score") > 0).alias("rule_hit"))
