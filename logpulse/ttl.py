"""Basic time-to-failure ("TTL") from the two LightGBM horizons.

risk5 / risk10 are calibrated chances that an attempt fails within 5 / 10 minutes. Treat failure time as
spread evenly inside each interval; the expected minutes until failure, given that it fails within 10, is
    TTL = 7.5 - 5 * risk5 / risk10      (2.5 min when risk5 ~ risk10: imminent; 7.5 min when risk5 ~ 0)
Only reported when risk10 reaches MEDIUM; otherwise there is no failure to count down to.
"""
from __future__ import annotations

import polars as pl

MEDIUM = 0.4


def ttl_expr(r5: str = "risk5", r10: str = "risk10") -> pl.Expr:
    a, b = pl.min_horizontal(pl.col(r5), pl.col(r10)), pl.col(r10)
    return pl.when(b >= MEDIUM).then(7.5 - 5 * a / b).otherwise(None).alias("ttl_min")


def ttl_min(r5: float | None, r10: float | None) -> float | None:
    """Scalar version of ttl_expr."""
    if r5 is None or r10 is None or r10 < MEDIUM:
        return None
    return 7.5 - 5 * min(r5, r10) / r10
