"""Anomaly Agent: combine the five layered detectors into scored, explained alerts.

  L1 rules     known failure templates and stack traces       rules.py
  L2 stats     robust z-score against the same role           stats.py
  L3 IForest   unusual combinations of window metrics         iforest.py
  L4 sequence  1-in-10,000 template transitions (Markov)      sequence.py
  L5 silence   executor stops logging without a goodbye       silence.py

  alert  = L1 rule hit | L5 silent exit                 # direct evidence of trouble
         | >= 2 of {L2, L3, L4} in the same minute      # two independent detectors agree
         | L2 hit in >= 2 of the last 3 minutes         # it persists
  normal = WARN/ERROR that is only lifecycle (executors exiting at app end)
         | volume spike with no error or latency change  # load, not trouble
         | L3 or L4 alone                                # unconfirmed

Every alert carries the detectors that fired, its top deviating metrics, up to
3 log lines, and `alert_at`: the earliest moment it could really be raised
(end of its minute; for a silent exit, after the grace period).

`python -m logpulse.detect.ensemble`
"""
from __future__ import annotations

import time
from datetime import timedelta

import polars as pl

from logpulse import config as C
from logpulse import signals as S
from logpulse.detect import iforest, rules, sequence, silence, stats

PROC = C.PROC
KEYS = ["app_id", "container_id"]
HIGH_FAMILIES = ["app_failed", "mem_kill", "driver_unreachable", "exec_lost"]
DETECTORS = [("rule_hit", "L1 rules"), ("stat_hit", "L2 stats"), ("if_hit", "L3 iforest"),
             ("seq_hit", "L4 sequence"), ("silence_hit", "L5 silence")]


def _no_sequence(f: pl.DataFrame) -> pl.DataFrame:
    return f.with_columns(
        pl.lit(0, pl.UInt32).alias("n_rare_trans"), pl.lit(None, pl.Float64).alias("seq_min_p"),
        pl.lit(None, pl.Utf8).alias("seq_example"), pl.lit(False).alias("seq_hit"), pl.lit(0.0).alias("seq_score"),
    )


def detect(feats: pl.DataFrame, seq_windows: pl.DataFrame | None = None) -> pl.DataFrame:
    f = rules.score(stats.score(iforest.score(feats)))
    f = silence.score(f)
    f = sequence.score(f, seq_windows) if seq_windows is not None else _no_sequence(f)
    f = f.sort(*KEYS, "window").with_columns(
        pl.col("stat_hit").cast(pl.Int32).rolling_sum(3, min_samples=1).over(KEYS).alias("stat_persist")
    )
    votes = pl.col("stat_hit").cast(pl.Int32) + pl.col("if_hit").cast(pl.Int32) + pl.col("seq_hit").cast(pl.Int32)
    n_det = pl.col("rule_hit").cast(pl.Int32) + pl.col("silence_hit").cast(pl.Int32) + votes
    direct = pl.col("rule_hit") | pl.col("silence_hit")
    f = f.with_columns(
        n_det.alias("n_detectors"),
        pl.concat_list([pl.when(pl.col(c)).then(pl.lit(name)) for c, name in DETECTORS])
        .list.drop_nulls().alias("detectors_fired"),
        (0.5 * pl.max_horizontal("rule_score", 0.9 * pl.col("silence_hit").cast(pl.Float64))
         + 0.3 * pl.col("stat_score") + 0.2 * pl.col("if_score") + 0.1 * pl.col("seq_score")
         + pl.when(n_det >= 2).then(0.1).otherwise(0.0)).clip(0, 1).alias("score"),
        (direct | (votes >= 2) | (pl.col("stat_persist") >= 2)).alias("is_anomaly"),
    )
    only_silence = pl.col("silence_hit") & ~pl.col("rule_hit") & (votes < 2) & (pl.col("stat_persist") < 2)
    f = f.with_columns(
        pl.when(pl.col("is_anomaly")).then(None)
        .when((pl.col("n_error") + pl.col("n_warn") > 0) & (pl.col("n_bad") == 0))
        .then(pl.lit("normal: lifecycle WARN/ERROR (executor exit at app end)"))
        .when(pl.col("z_n_events") > stats.Z_THRESHOLD)
        .then(pl.lit("normal: load spike, no error or latency change"))
        .when(pl.col("if_hit") | pl.col("seq_hit")).then(pl.lit("unconfirmed: one detector only"))
        .alias("normal_reason"),
        pl.when(~pl.col("is_anomaly")).then(None)
        .when(pl.col("rule_family").is_in(HIGH_FAMILIES) | pl.col("silence_hit") | (pl.col("score") >= 0.7))
        .then(pl.lit("High"))
        .when(pl.col("score") >= 0.4).then(pl.lit("Medium"))
        .otherwise(pl.lit("Low")).alias("severity"),
        (pl.col("window") + timedelta(minutes=1)
         + pl.when(only_silence).then(timedelta(minutes=silence.GRACE_MIN)).otherwise(timedelta(0)))
        .alias("alert_at"),
    )
    return f


def evidence(alerts: pl.DataFrame, per_window: int = 3) -> pl.DataFrame:
    """Up to N WARN/ERROR/exception/rare lines per alert window."""
    rare = S.rare_template_ids()
    life = [t for ids in S.resolve(S.LIFECYCLE_SIGNALS).values() for t in ids]
    keys = alerts.select(*KEYS, "window").unique()
    lines = (
        pl.scan_parquet(C.events_path())
        .filter(
            (pl.col("level").is_in(["WARN", "ERROR"]) & ~pl.col("template_id").is_in(life))
            | (pl.col("trace_lines") > 0) | pl.col("template_id").is_in(rare)
        )
        .with_columns(pl.col("ts").dt.truncate("1m").alias("window"))
        .join(keys.lazy(), on=[*KEYS, "window"], how="inner")
        .sort("line_no")
        .group_by(*KEYS, "window")
        .agg(
            pl.concat_str(
                pl.col("ts").dt.strftime("%H:%M:%S"), pl.lit(" "), pl.col("level"), pl.lit(" "),
                pl.col("component"), pl.lit(": "), pl.col("content").str.slice(0, 240),
            ).head(per_window).alias("evidence"),
            pl.col("stacktrace").drop_nulls().first().str.slice(0, 600).alias("stacktrace"),
        )
        .collect()
    )
    return alerts.join(lines, on=[*KEYS, "window"], how="left")


def explain(df: pl.DataFrame) -> pl.DataFrame:
    zcols = [f"z_{m}" for m in stats.ALERTING]
    tops = [
        ", ".join(f"{m} z={z:.1f}" for m, z in stats.top_features(r)) for r in df.select(zcols).iter_rows(named=True)
    ]
    return df.with_columns(pl.Series("top_metrics", tops, dtype=pl.Utf8))


def main() -> None:
    t0 = time.time()
    out = C.out_dir()
    feats = pl.read_parquet(out / "features.parquet")
    scored = detect(feats, sequence.window_scores(C.events_path()))
    keep = [c for c in scored.columns if not c.startswith("is_") or c in ("is_driver", "is_anomaly")]
    scored.select(keep).write_parquet(out / "scores.parquet")

    flagged = scored.filter(pl.col("is_anomaly") | pl.col("normal_reason").is_not_null())
    flagged = explain(evidence(flagged))
    out_cols = [
        *KEYS, "window", "alert_at", "host", "executor_id", "is_driver", "attempt", "is_anomaly", "severity",
        "score", "n_detectors", "detectors_fired", "rule_family", "stat_metrics", "top_metrics", "if_score",
        "n_rare_trans", "seq_example", "silence_gap_min", "normal_reason", "n_events", "n_bad", "task_s_p95",
        "mem_used_pct", "fetch_ms_p95", "bcast_ms_p95", "evidence", "stacktrace",
    ]
    flagged.select(out_cols).sort("score", descending=True).write_parquet(out / "anomalies.parquet")

    a = flagged.filter(pl.col("is_anomaly"))
    print(f"[{C.dataset()}] scored {scored.height:,} windows in {time.time() - t0:.0f}s")
    print(f"alerts: {a.height:,} windows | containers {a['container_id'].n_unique()} | apps {a['app_id'].n_unique()}")
    active = scored.filter(pl.col("n_events") > 0)
    print("detector hit rate on active windows:",
          {name: f"{active[c].mean():.2%}" for c, name in DETECTORS})
    print(a["severity"].value_counts().sort("count", descending=True))
    print(a["detectors_fired"].list.join(" + ").value_counts().sort("count", descending=True).head(10))
    print(flagged.filter(~pl.col("is_anomaly"))["normal_reason"].value_counts().sort("count", descending=True))


if __name__ == "__main__":
    main()
