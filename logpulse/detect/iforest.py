"""L3 Isolation Forest over the shape of each active window: how many events,
which kind, how slow. Catches unusual *combinations* the per-metric z misses."""
from __future__ import annotations

import numpy as np
import polars as pl
from sklearn.ensemble import IsolationForest

FEATURES = [
    "n_events", "n_bad", "n_exceptions", "n_rare", "n_templates", "tasks_started", "tasks_finished",
    "task_s_p95", "bcast_ms_p95", "fetch_ms_p95", "py_ms_p95", "mem_used_pct", "inflight",
]
CONTAMINATION = 0.01


def matrix(f: pl.DataFrame) -> np.ndarray:
    cols = []
    for c in FEATURES:
        x = pl.col(c).cast(pl.Float64)
        cols.append((x.fill_null(0).log1p() if c != "mem_used_pct" else x.fill_null(0)).alias(c))
        if c in ("task_s_p95", "bcast_ms_p95", "fetch_ms_p95", "py_ms_p95", "mem_used_pct"):
            cols.append(pl.col(c).is_null().cast(pl.Float64).alias(f"{c}_missing"))
    cols.append(pl.col("is_driver").cast(pl.Float64))
    return f.select(cols).to_numpy()


def score(f: pl.DataFrame, seed: int = 7) -> pl.DataFrame:
    active = pl.col("n_events") > 0
    idx = f.with_row_index("_i").filter(active)["_i"].to_numpy()
    X = matrix(f.filter(active))
    model = IsolationForest(n_estimators=300, contamination=CONTAMINATION, random_state=seed, n_jobs=-1).fit(X)
    raw = -model.score_samples(X)  # higher = more anomalous
    lo, hi = np.quantile(raw, 0.5), np.quantile(raw, 0.999)
    norm = np.clip((raw - lo) / max(hi - lo, 1e-9), 0, 1)
    hit = model.predict(X) == -1
    s = np.zeros(f.height)
    h = np.zeros(f.height, dtype=bool)
    s[idx], h[idx] = norm, hit
    return f.with_columns(pl.Series("if_score", s), pl.Series("if_hit", h))
