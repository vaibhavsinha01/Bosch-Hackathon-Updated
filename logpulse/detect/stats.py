"""L2 statistics: robust z-scores against the population of the same role.

Baselines are per role (driver vs executor) and only over active windows.
Scale = max(1.4826*MAD, (p99 - p50)/3) so mostly-zero counts don't explode.
"""
from __future__ import annotations

import numpy as np
import polars as pl

# metric -> transform. All are "high is bad".
METRICS = {
    "n_bad": "log1p",
    "n_exceptions": "log1p",
    "n_rare": "log1p",
    "err_rate": "raw",
    "task_s_p95": "log1p",
    "bcast_ms_p95": "log1p",
    "fetch_ms_p95": "log1p",
    "py_ms_p95": "log1p",
    "mem_used_pct": "raw",
    "n_events": "log1p",  # volume: used to *explain* spikes, never alerts alone
}
Z_THRESHOLD = 4.0
ALERTING = [m for m in METRICS if m != "n_events"]


def _x(m: str) -> pl.Expr:
    c = pl.col(m).cast(pl.Float64)
    return c.log1p() if METRICS[m] == "log1p" else c


def score(f: pl.DataFrame) -> pl.DataFrame:
    active = f.filter(pl.col("n_events") > 0)
    base = active.group_by("is_driver").agg(
        *[e for m in METRICS for e in (
            _x(m).median().alias(f"{m}__med"),
            (_x(m) - _x(m).median()).abs().median().alias(f"{m}__mad"),
            _x(m).quantile(0.99).alias(f"{m}__p99"),
        )]
    )
    f = f.join(base, on="is_driver", how="left")
    zs = []
    for m in METRICS:
        scale = pl.max_horizontal(1.4826 * pl.col(f"{m}__mad"), (pl.col(f"{m}__p99") - pl.col(f"{m}__med")) / 3, pl.lit(1e-6))
        zs.append(((_x(m) - pl.col(f"{m}__med")) / scale).fill_null(0).fill_nan(0).alias(f"z_{m}"))
    f = f.with_columns(zs).drop([c for c in f.columns if "__" in c])
    zcols = [f"z_{m}" for m in ALERTING]
    return f.with_columns(
        pl.max_horizontal(zcols).alias("stat_z"),
        pl.concat_list([pl.when(pl.col(c) > Z_THRESHOLD).then(pl.lit(c[2:])) for c in zcols])
        .list.drop_nulls().alias("stat_metrics"),
    ).with_columns(
        (pl.col("stat_z") > Z_THRESHOLD).alias("stat_hit"),
        (pl.col("stat_z") / (2 * Z_THRESHOLD)).clip(0, 1).alias("stat_score"),
    )


def top_features(row_z: dict[str, float], k: int = 3) -> list[tuple[str, float]]:
    items = [(m, row_z.get(f"z_{m}", 0.0)) for m in ALERTING]
    items = [(m, z) for m, z in items if z is not None and np.isfinite(z) and z > 2]
    return sorted(items, key=lambda t: -t[1])[:k]
