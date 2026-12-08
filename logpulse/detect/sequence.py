"""L4 sequence: a first-order Markov model over each container's template
sequence (a cheap, explainable stand-in for DeepLog).

P(next template | current template) is counted over every container (no
labels). A transition is *rare* when P < P_RARE and the current template was
seen at least MIN_SUPPORT times, so the estimate is reliable: with >= 1,000
observations a 1-in-10,000 event is expected about 0.1 times. A window with a
rare transition shows an out-of-order or never-seen lifecycle step.

Thresholds are fixed up front (1 in 10,000), not tuned on labels. Measured on
the filtered set: a rare transition appears in 1.3% of clean-app windows and
9.2% of windows in apps with failure evidence. At P < 1e-3 the two rates were
17% and 27%: interleaved task threads make 1-in-1,000 transitions routine.

L4 only *votes*: it needs a second detector to raise an alert.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

KEYS = ["app_id", "container_id"]
P_RARE = 1e-4
MIN_SUPPORT = 1_000


def transition_table(events: pl.LazyFrame) -> pl.DataFrame:
    seq = (
        events.select(*KEYS, "line_no", "template_id")
        .sort(*KEYS, "line_no")
        .with_columns(pl.col("template_id").shift(1).over(KEYS).alias("prev"))
        .filter(pl.col("prev").is_not_null())
    )
    pairs = seq.group_by("prev", "template_id").len().collect()
    support = pairs.group_by("prev").agg(pl.col("len").sum().alias("support"))
    return pairs.join(support, on="prev").with_columns((pl.col("len") / pl.col("support")).alias("p"))


def window_scores(events_path: Path) -> pl.DataFrame:
    """KEYS, window, n_rare_trans, seq_min_p, seq_example (the rarest transition)."""
    events = pl.scan_parquet(events_path)
    table = transition_table(events)
    seq = (
        events.select(*KEYS, "line_no", "ts", "template_id")
        .sort(*KEYS, "line_no")
        .with_columns(pl.col("template_id").shift(1).over(KEYS).alias("prev"),
                      pl.col("ts").dt.truncate("1m").alias("window"))
        .filter(pl.col("prev").is_not_null())
        .join(table.lazy().select("prev", "template_id", "p", "support"), on=["prev", "template_id"])
        .with_columns(((pl.col("p") < P_RARE) & (pl.col("support") >= MIN_SUPPORT)).alias("rare"))
    )
    return (
        seq.group_by(*KEYS, "window")
        .agg(
            pl.col("rare").sum().alias("n_rare_trans"),
            pl.col("p").filter(pl.col("support") >= MIN_SUPPORT).min().alias("seq_min_p"),
            (pl.col("prev") + pl.lit(" -> ") + pl.col("template_id"))
            .filter(pl.col("rare")).first().alias("seq_example"),
        )
        .collect()
    )


def score(f: pl.DataFrame, windows: pl.DataFrame) -> pl.DataFrame:
    return (
        f.join(windows, on=[*KEYS, "window"], how="left")
        .with_columns(pl.col("n_rare_trans").fill_null(0))
        .with_columns(
            (pl.col("n_rare_trans") >= 1).alias("seq_hit"),
            # 1e-4 -> 0.33, 1e-5 -> 0.67, 1e-6 -> 1.0: how far below 1-in-1,000 the rarest step is
            pl.when(pl.col("n_rare_trans") >= 1)
            .then(((-pl.col("seq_min_p").log10() - 3) / 3).clip(0, 1))
            .otherwise(0.0).alias("seq_score"),
        )
    )
