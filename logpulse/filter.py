"""Filter Agent: shrink the event table before metrics and detection.

Three cuts, each chosen so the detectors lose nothing they use:

1. Rows. Drop 7 INFO templates that repeat once per task or per cached block
   and carry no metric and no failure meaning (`signals.REDUNDANT_SIGNALS`).
   Their per-minute counts go to `dropped_counts.parquet`, so volume features
   (events per minute, distinct templates per minute) stay exact. A row is
   never dropped if it is WARN/ERROR or has a stack trace attached.
2. Columns. Drop `masked`: it was only needed to mine templates.
3. Apps. Keep every app with failure evidence (a failure-signal template, a
   executor JVM crash, or YARN retried it). From the clean apps keep a seeded
   sample of `clean_fraction` in each size band (min 1 per band), so short,
   medium and very long jobs all stay represented. Each kept app gets
   weight = apps in its band / apps kept from its band, so app-level
   false-alarm rate and precision measured on the sample are re-weighted to
   the full population (inverse-probability weighting).

`python -m logpulse.filter [--clean-fraction 0.25] [--seed 7] [--all-apps]`
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import polars as pl

from logpulse import signals as S
from logpulse.config import (APPS_MANIFEST, DROPPED_COUNTS, FILTER_REPORT, FILTERED_EVENTS,
                             FULL_EVENTS, PROC)

KEYS = ["app_id", "container_id"]
SIZE_BANDS = [(10_000, "a: <10k events"), (100_000, "b: 10k-100k"), (1_000_000, "c: 100k-1M"),
              (float("inf"), "d: 1M+")]


def _size_band(n: int) -> str:
    return next(label for limit, label in SIZE_BANDS if n < limit)


def _rank(app_id: str, seed: int) -> str:
    """Deterministic pseudo-random order, stable across machines and polars versions."""
    return hashlib.md5(f"{seed}:{app_id}".encode()).hexdigest()


def droppable_expr(redundant_ids: list[str]) -> pl.Expr:
    return (
        pl.col("template_id").is_in(redundant_ids)
        & (pl.col("level") == "INFO")
        & (pl.col("trace_lines") == 0)
    )


def app_manifest(events: pl.LazyFrame, clean_fraction: float, seed: int, all_apps: bool,
                 fail_ids: list[str] | None = None) -> pl.DataFrame:
    fail = fail_ids if fail_ids is not None else [t for ids in S.resolve(S.FAILURE_SIGNALS).values() for t in ids]
    apps = events.group_by("app_id").agg(
        pl.len().alias("events"),
        pl.col("template_id").is_in(fail).any().alias("has_failure_signal"),
        pl.col("stacktrace").str.contains(S.STACK_SIGNALS["executor_crash"]).any().fill_null(False)
        .alias("has_executor_crash"),
        (pl.col("attempt").max() > 1).alias("retried"),
    ).collect()
    apps = apps.with_columns(
        (pl.col("has_failure_signal") | pl.col("has_executor_crash") | pl.col("retried")).alias("failure_evidence"),
        pl.col("events").map_elements(_size_band, return_dtype=pl.Utf8).alias("size_band"),
        pl.col("app_id").map_elements(lambda a: _rank(a, seed), return_dtype=pl.Utf8).alias("_rank"),
    ).with_columns(
        pl.when(pl.col("failure_evidence")).then(pl.lit("failure evidence"))
        .otherwise(pl.lit("clean ") + pl.col("size_band")).alias("stratum")
    )
    apps = apps.sort("stratum", "_rank").with_columns(
        pl.len().over("stratum").alias("stratum_apps"),
        pl.int_range(pl.len()).over("stratum").alias("_pos"),
    )
    if all_apps:
        n_keep = pl.col("stratum_apps")
    else:
        n_keep = (
            pl.when(pl.col("failure_evidence")).then(pl.col("stratum_apps"))
            .otherwise((pl.col("stratum_apps") * clean_fraction).round().clip(lower_bound=1))
        ).cast(pl.Int64)
    apps = apps.with_columns(n_keep.alias("stratum_kept")).with_columns(
        (pl.col("_pos") < pl.col("stratum_kept")).alias("kept"),
        (pl.col("stratum_apps") / pl.col("stratum_kept")).alias("weight"),
    )
    return apps.drop("_rank", "_pos").sort("app_id")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clean-fraction", type=float, default=0.25)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--all-apps", action="store_true", help="row and column cuts only, keep every app")
    args, _ = ap.parse_known_args()

    t0 = time.time()
    events = pl.scan_parquet(FULL_EVENTS)
    manifest = app_manifest(events, args.clean_fraction, args.seed, args.all_apps)
    manifest.write_parquet(APPS_MANIFEST)
    kept_apps = manifest.filter("kept")["app_id"].to_list()

    red_by_name = S.resolve(S.REDUNDANT_SIGNALS)
    red_ids = [t for ids in red_by_name.values() for t in ids]
    name_of = {t: name for name, ids in red_by_name.items() for t in ids}
    drop = droppable_expr(red_ids)
    kept_scan = events.filter(pl.col("app_id").is_in(kept_apps))

    kept_scan.filter(~drop).drop("masked").sink_parquet(
        FILTERED_EVENTS, compression="zstd", row_group_size=500_000
    )

    dropped = (
        kept_scan.filter(drop)
        .select(*KEYS, pl.col("ts").dt.truncate("1m").alias("window"),
                pl.col("template_id").replace_strict(name_of, return_dtype=pl.Utf8).alias("sig"))
        .group_by(*KEYS, "window", "sig").len()
        .collect()
    )
    wide = dropped.pivot(on="sig", index=[*KEYS, "window"], values="len").fill_null(0)
    wide = wide.rename({n: f"n_drop_{n}" for n in red_by_name if n in wide.columns})
    for n in red_by_name:  # every column present even if a signal never occurs in the sample
        if f"n_drop_{n}" not in wide.columns:
            wide = wide.with_columns(pl.lit(0, pl.UInt32).alias(f"n_drop_{n}"))
    wide.write_parquet(DROPPED_COUNTS)

    full = events.select(pl.len().alias("events"), pl.col("app_id").n_unique().alias("apps"),
                         pl.col("container_id").n_unique().alias("containers")).collect().row(0, named=True)
    filt = pl.scan_parquet(FILTERED_EVENTS).select(
        pl.len().alias("events"), pl.col("app_id").n_unique().alias("apps"),
        pl.col("container_id").n_unique().alias("containers"),
        pl.col("level").is_in(["WARN", "ERROR"]).sum().alias("warn_error"),
    ).collect().row(0, named=True)
    full_we = events.select(pl.col("level").is_in(["WARN", "ERROR"]).sum()).collect().item()
    kept_we = events.filter(pl.col("app_id").is_in(kept_apps)).select(
        pl.col("level").is_in(["WARN", "ERROR"]).sum()).collect().item()
    by_template = (
        events.filter(drop)
        .group_by("template_id").len()
        .collect()
        .with_columns(pl.col("template_id").replace_strict(name_of, return_dtype=pl.Utf8).alias("signal"))
        .sort("len", descending=True)
    )
    strata = manifest.group_by("stratum").agg(
        pl.len().alias("apps"), pl.col("kept").sum().alias("kept"),
        pl.col("events").sum().alias("events"),
        pl.col("events").filter(pl.col("kept")).sum().alias("events_kept"),
        pl.col("weight").first().round(2).alias("weight"),
    ).sort("stratum")
    mb = lambda p: round(p.stat().st_size / 1024**2, 1)  # noqa: E731
    report = {
        "params": {"clean_fraction": args.clean_fraction, "seed": args.seed, "all_apps": args.all_apps},
        "raw_lines": 33_236_604,
        "full": {**full, "size_mb": mb(FULL_EVENTS), "warn_error": full_we},
        "filtered": {**filt, "size_mb": mb(FILTERED_EVENTS)},
        "warn_error_kept_in_kept_apps": filt["warn_error"] == kept_we,
        "rows_dropped_by_template_all_apps": {r["signal"]: r["len"] for r in by_template.iter_rows(named=True)},
        "strata": strata.to_dicts(),
        "seconds": round(time.time() - t0, 1),
    }
    FILTER_REPORT.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    PROC.mkdir(exist_ok=True)
    print(f"filter: {full['events']:,} -> {filt['events']:,} events "
          f"({1 - filt['events'] / full['events']:.0%} smaller), apps {full['apps']} -> {filt['apps']}, "
          f"{report['full']['size_mb']} MB -> {report['filtered']['size_mb']} MB | "
          f"WARN/ERROR of kept apps all kept: {report['warn_error_kept_in_kept_apps']} | {report['seconds']}s")
    print(strata)


if __name__ == "__main__":
    main()
