"""Recommender: incident -> runbook actions, a confidence, and a recovery ETA
measured from past incidents.

  match strength  the pattern's strength x how it matched the incident:
                  1.0 its root-cause type or scope, 0.7 another type in the
                  incident, 0.6 only its text in the failure lines
  confidence      match strength x the predictor's failure risk during the
                  incident (roadmap 5.3); high only when the pattern fits AND
                  the app is in real danger
  ETA             median minutes from incident start until YARN brought up a
                  new executor for the app or the app ended, over past
                  incidents whose top pattern was the same (with n)

`python -m logpulse.recommend` -> recommendations.parquet
"""
from __future__ import annotations

import re
import time
from functools import lru_cache
from pathlib import Path

import polars as pl
import yaml

from logpulse import config as C

RUNBOOK = Path(__file__).with_name("runbook.yaml")
TOP_K = 2
NO_RISK = 0.5  # neutral risk when the predictor has no row for the incident's minutes


@lru_cache(maxsize=1)
def runbook() -> list[dict]:
    return yaml.safe_load(RUNBOOK.read_text(encoding="utf-8"))["patterns"]


def match(incident: dict, text: str) -> list[dict]:
    """Patterns that fit one incident, strongest first."""
    root, scope, types = incident["root_type"], incident["scope"], set(incident["types"])
    out = []
    for p in runbook():
        p_types, p_scopes = set(p.get("types", [])), set(p.get("scopes", []))
        rx = p.get("text")
        if root in p_types or scope in p_scopes:
            how, cover = ("root cause type" if root in p_types else f"{scope} scope"), 1.0
        elif types & p_types:
            how, cover = "type in the incident: " + ", ".join(sorted(types & p_types)), 0.7
        elif rx and re.search(rx, text):
            how, cover = "text in the failure lines", 0.6
        else:
            continue
        out.append({"pattern": p["id"], "title": p["title"], "actions": p["actions"],
                    "match_strength": round(p["strength"] * cover, 3), "matched_by": how})
    out.sort(key=lambda r: -r["match_strength"])
    return out[:TOP_K]


def recovery(incidents: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Minutes from incident start to the next new executor of the same app
    (YARN replaced what was lost) or to the app's end, whichever comes first."""
    first_seen = (
        scores.filter((pl.col("n_events") > 0) & ~pl.col("is_driver"))
        .group_by("app_id", "container_id").agg(pl.col("window").min().alias("seen"))
    )
    app_end = scores.filter(pl.col("n_events") > 0).group_by("app_id").agg(pl.col("window").max().alias("app_end"))
    nxt = (
        incidents.select("incident_id", "app_id", "start")
        .join(first_seen, on="app_id", how="left")
        .filter(pl.col("seen") > pl.col("start"))
        .group_by("incident_id").agg(pl.col("seen").min().alias("next_executor"))
    )
    return (
        incidents.select("incident_id", "app_id", "start")
        .join(nxt, on="incident_id", how="left").join(app_end, on="app_id", how="left")
        .with_columns(
            ((pl.min_horizontal("next_executor", "app_end") - pl.col("start")).dt.total_seconds() / 60)
            .alias("recovery_min"),
            pl.when(pl.col("next_executor").is_not_null() & (pl.col("next_executor") <= pl.col("app_end")))
            .then(pl.lit("new executor")).otherwise(pl.lit("app ended")).alias("recovered_by"),
        )
        .select("incident_id", "recovery_min", "recovered_by")
    )


def incident_risk(incidents: pl.DataFrame, preds: pl.DataFrame) -> pl.DataFrame:
    """Highest calibrated 10-min risk while the incident was open (from its
    first minute to its last); else the last risk before it."""
    p = preds.select("app_id", "attempt", "window", "risk10")
    j = incidents.select("incident_id", "app_id", "attempt", "start", "end").join(p, on=["app_id", "attempt"])
    during = (j.filter(pl.col("window").is_between("start", "end"))
              .group_by("incident_id").agg(pl.col("risk10").max().alias("risk")))
    before = (j.filter(pl.col("window") < pl.col("start")).sort("window")
              .group_by("incident_id").agg(pl.col("risk10").last().alias("risk_before")))
    return (incidents.select("incident_id").join(during, on="incident_id", how="left")
            .join(before, on="incident_id", how="left")
            .select("incident_id", pl.coalesce("risk", "risk_before").alias("risk")))


def build(incidents: pl.DataFrame, alerts: pl.DataFrame, scores: pl.DataFrame, preds: pl.DataFrame) -> pl.DataFrame:
    text = alerts.group_by("incident_id").agg(
        pl.concat_str(pl.col("fail_text").fill_null(""), pl.col("evidence").list.join(" ").fill_null(""),
                      pl.col("stacktrace").fill_null(""), separator=" ").str.join(" ").alias("text"))
    texts = dict(zip(text["incident_id"], text["text"]))
    rows = []
    for inc in incidents.iter_rows(named=True):
        for rank, m in enumerate(match(inc, texts.get(inc["incident_id"], "")), 1):
            rows.append({"incident_id": inc["incident_id"], "app_id": inc["app_id"], "attempt": inc["attempt"],
                         "rank": rank, **m})
    rec = pl.DataFrame(rows)
    rec = (
        rec.join(incident_risk(incidents, preds), on="incident_id", how="left")
        .join(recovery(incidents, scores), on="incident_id", how="left")
        .join(incidents.select("incident_id", "followed_by_failure", "target", "scope", "why", "start"),
              on="incident_id", how="left")
    )
    # data-derived expectations per pattern, over incidents where it ranked first
    hist = rec.filter(pl.col("rank") == 1).group_by("pattern").agg(
        pl.col("recovery_min").median().alias("eta_min"),
        pl.len().alias("eta_n"),
        pl.col("followed_by_failure").mean().alias("pattern_failure_rate"),
        (pl.col("recovered_by") == "new executor").mean().alias("pattern_replaced_rate"),
    )
    return (
        rec.join(hist, on="pattern", how="left")
        .with_columns(pl.col("risk").is_null().alias("risk_missing"))
        .with_columns(
            (pl.col("match_strength") * pl.col("risk").fill_null(NO_RISK)).round(3).alias("confidence"),
        )
        .sort("start", "rank")
    )


def main() -> None:
    t0 = time.time()
    out = C.out_dir()
    incidents = pl.read_parquet(out / "incidents.parquet")
    alerts = pl.read_parquet(out / "alerts_enriched.parquet")
    scores = pl.read_parquet(out / "scores.parquet", columns=["app_id", "container_id", "window", "n_events",
                                                               "is_driver"])
    preds = pl.read_parquet(out / "predictions.parquet")
    rec = build(incidents, alerts, scores, preds)
    rec.write_parquet(out / "recommendations.parquet")
    top = rec.filter(pl.col("rank") == 1)
    print(f"[{C.dataset()}] {rec.height} recommendations for {top.height} incidents | {time.time() - t0:.1f}s")
    print(top.group_by("pattern", "title").agg(
        pl.len().alias("incidents"), pl.col("eta_min").first().round(1), pl.col("pattern_failure_rate").first().round(2),
        pl.col("confidence").median().round(2).alias("median_conf"),
    ).sort("incidents", descending=True))


if __name__ == "__main__":
    main()
