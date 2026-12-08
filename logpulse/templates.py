"""Template step: Drain3 over the unique masked messages of the whole corpus,
then write `events.parquet` (all events + template_id) and `templates.parquet`.

`python -m logpulse.templates`
"""
from __future__ import annotations

import time
from pathlib import Path

import polars as pl

from logpulse import clean
from logpulse.parse import mine_templates

PROC = Path("data/processed")


def main() -> None:
    t0 = time.time()
    events = pl.scan_parquet(PROC / "events" / "*.parquet")
    uniq = (
        events.group_by("masked")
        .agg(
            pl.col("clean_text").first(),
            pl.len().alias("n"),
            (pl.col("level") == "ERROR").sum().alias("n_error"),
            (pl.col("level") == "WARN").sum().alias("n_warn"),
            pl.col("component").mode().first().alias("component"),
            pl.col("app_id").n_unique().alias("n_apps"),
        )
        .collect()
    )
    keys = uniq["clean_text"] if clean.enabled() else uniq["masked"]
    mapping = mine_templates(uniq["masked"].to_list(), keys.to_list())
    tmpl = (
        uniq.join(mapping, on="masked")
        .group_by("template_id")
        .agg(
            pl.col("template").first(),
            pl.col("component").first(),
            pl.col("n").sum(),
            pl.col("n_error").sum(),
            pl.col("n_warn").sum(),
            pl.col("n_apps").max(),
        )
        .with_columns(
            pl.when(pl.col("n_error") > 0).then(pl.lit("ERROR"))
            .when(pl.col("n_warn") > 0).then(pl.lit("WARN"))
            .otherwise(pl.lit("INFO")).alias("severity")
        )
        .sort("n", descending=True)
    )
    tmpl.write_parquet(PROC / "templates.parquet")

    # Driver containers only log their IP; ingest learned "mesos-slave-08/10.10.34.18" pairs.
    host_ip = pl.scan_parquet(PROC / "host_ip.parquet").unique("ip")
    (
        events.join(mapping.lazy().select("masked", "template_id"), on="masked", how="left")
        .join(host_ip.rename({"host": "_hostname"}), left_on="host", right_on="ip", how="left")
        .with_columns(pl.coalesce("_hostname", "host").alias("host"))
        .drop("_hostname")
        .sort(["app_id", "container_id", "line_no"])
        .sink_parquet(PROC / "events.parquet", compression="zstd", row_group_size=500_000)
    )
    n = pl.scan_parquet(PROC / "events.parquet").select(pl.len()).collect().item()
    print(f"{uniq.height} unique masked -> {tmpl.height} templates "
          f"({(tmpl['severity'] != 'INFO').sum()} WARN/ERROR) | {n:,} events written | {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
