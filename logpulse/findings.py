"""Findings: the Day 1 checkpoint report, computed from the pipeline outputs.

Answers the checkpoint: how we explored the logs, which key patterns we found,
and which early signals indicate risk (with evidence and lead times).

Early-warning check: an app that YARN retried (an attempt-2 container exists)
had a failed attempt 1. We never used that fact for detection, so it is an
independent label: did we alert inside attempt 1, and how long before it ended?
Lead time is measured from `alert_at`, the earliest moment an alert could
really be raised (end of its minute), never from the start of the minute.

`python -m logpulse.findings` -> reports/day1_findings.md + findings.json
(`LOGPULSE_DATASET=full` writes reports/day1_findings_full.md and data/processed/full/).
"""
from __future__ import annotations

import json
from datetime import datetime

import polars as pl

from logpulse import config as C
from logpulse import signals as S
from logpulse.detect.ensemble import DETECTORS

PROC = C.PROC
DETECTOR_MEANING = {
    "L1 rules": "known failure templates and JVM crash traces",
    "L2 stats": "robust z > 4 on errors, exceptions, rare templates or latency",
    "L3 iforest": "unusual combination of the window's metrics (1% budget)",
    "L4 sequence": "a 1-in-10,000 template transition",
    "L5 silence": "executor log ends without a goodbye while its app runs on",
}


def _md(df: pl.DataFrame) -> str:
    cols = df.columns
    rows = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in df.iter_rows():
        rows.append("| " + " | ".join("" if v is None else str(v).replace("|", "\\|") for v in r) + " |")
    return "\n".join(rows)


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def dataset_stats() -> dict:
    """Exploration numbers always describe the full parsed dataset."""
    e = pl.scan_parquet(C.FULL_EVENTS)
    s = e.select(
        pl.len().alias("events"),
        pl.col("app_id").n_unique().alias("apps"),
        pl.col("container_id").n_unique().alias("containers"),
        pl.col("host").n_unique().alias("hosts"),
        pl.col("ts").min().alias("start"),
        pl.col("ts").max().alias("end"),
        (pl.col("level") == "ERROR").sum().alias("errors"),
        (pl.col("level") == "WARN").sum().alias("warns"),
        (pl.col("trace_lines") > 0).sum().alias("with_stacktrace"),
        pl.col("app_id").filter(pl.col("stacktrace").str.contains(S.STACK_SIGNALS["launch_fail"]))
        .n_unique().alias("apps_with_launch_fail"),
        pl.col("app_id").filter(pl.col("stacktrace").str.contains(S.STACK_SIGNALS["executor_crash"]))
        .n_unique().alias("apps_with_executor_crash"),
    ).collect().row(0, named=True)
    # does the chronic launch failure predict app failure?
    terminal = S.resolve(S.FAILURE_SIGNALS)["app_failed"]
    lf = e.group_by("app_id").agg(
        pl.col("stacktrace").str.contains(S.STACK_SIGNALS["launch_fail"]).any().fill_null(False).alias("lf"),
        ((pl.col("attempt").max() > 1) | pl.col("template_id").is_in(terminal).any()).alias("failed"),
    ).collect()
    s["launch_fail_app_fail_rate"] = lf.filter("lf")["failed"].mean()
    s["other_app_fail_rate"] = lf.filter(~pl.col("lf"))["failed"].mean()
    t = pl.read_parquet(PROC / "templates.parquet")
    s["templates"] = t.height
    s["warn_error_templates"] = int((t["severity"] != "INFO").sum())
    s["raw_lines"] = 33_236_604
    return s


def failed_attempts() -> pl.DataFrame:
    """(app_id, attempt, fail_time) for every attempt that failed.

    Failed = it logged a terminal failure (`Final app status: FAILED`, nonzero
    user exit, ...) or it is attempt 1 of an app YARN retried. fail_time = the
    first terminal event, else the attempt's last log line.
    """
    terminal = S.resolve(S.FAILURE_SIGNALS)["app_failed"]
    e = pl.scan_parquet(C.events_path())
    att = e.group_by("app_id", "attempt").agg(
        pl.col("ts").max().alias("att_end"),
        pl.col("ts").filter(pl.col("template_id").is_in(terminal)).min().alias("terminal_ts"),
    ).collect()
    retried = att.group_by("app_id").agg((pl.col("attempt").max() > 1).alias("retried"))
    return (
        att.join(retried, on="app_id")
        .filter(pl.col("terminal_ts").is_not_null() | (pl.col("retried") & (pl.col("attempt") == 1)))
        .with_columns(pl.coalesce("terminal_ts", "att_end").alias("fail_time"))
        .select("app_id", "attempt", "fail_time", pl.col("terminal_ts").is_not_null().alias("explicit"))
    )


def early_warning(alerts: pl.DataFrame) -> tuple[pl.DataFrame, dict]:
    """Lead time = fail_time - alert_at of the first alert in an earlier minute,
    ignoring the terminal event itself (that is the failure, not a warning)."""
    fails = failed_attempts()
    pre = (
        alerts.join(fails, on=["app_id", "attempt"])
        .filter(
            (pl.col("window") < pl.col("fail_time").dt.truncate("1m"))
            & (pl.col("alert_at") <= pl.col("fail_time"))
            & (pl.col("rule_family") != "app_failed").fill_null(True)
        )
        .sort("alert_at")
        .group_by("app_id", "attempt")
        .agg(
            pl.col("alert_at").first().alias("first_alert"),
            pl.col("rule_family").first().alias("first_family"),
            pl.col("detectors_fired").first().alias("first_detectors"),
            pl.col("stat_metrics").first().alias("first_metrics"),
            pl.col("alert_at").filter(pl.col("severity") == "High").first().alias("first_high"),
            pl.len().alias("alerts"),
        )
    )
    lead = fails.join(pre, on=["app_id", "attempt"], how="left").with_columns(
        ((pl.col("fail_time") - pl.col("first_alert")).dt.total_seconds() / 60).alias("lead_min"),
        ((pl.col("fail_time") - pl.col("first_high")).dt.total_seconds() / 60).alias("lead_high_min"),
        pl.when(pl.col("first_family").is_not_null()).then(pl.col("first_family"))
        .when(pl.col("first_detectors").list.contains("L5 silence")).then(pl.lit("silent exit (L5)"))
        .when(pl.col("first_metrics").list.len() > 0).then(pl.col("first_metrics").list.join(", "))
        .otherwise(pl.col("first_detectors").list.join(" + ")).alias("first_signal"),
    )
    caught = lead.filter(pl.col("first_alert").is_not_null())
    summary = {
        "failed_attempts": lead.height,
        "explicit_failures": int(lead["explicit"].sum()),
        "warned_before_failure": caught.height,
        "median_lead_min": caught["lead_min"].median(),
        "p75_lead_min": caught["lead_min"].quantile(0.75),
        "median_lead_high_min": caught["lead_high_min"].median(),
        "warned_5min_ahead": int((caught["lead_min"] >= 5).sum()),
    }
    return lead, summary


def validation(alerts: pl.DataFrame) -> dict:
    """App level, against the YARN-retry label. On the filtered set every
    retried app is kept (weight 1) and clean apps are a stratified sample, so
    false alarms are re-weighted by each app's inverse sampling probability."""
    apps = (
        pl.scan_parquet(C.events_path()).group_by("app_id")
        .agg((pl.col("attempt").max() > 1).alias("retried")).collect()
        .join(alerts.group_by("app_id").agg(pl.len().alias("n")), on="app_id", how="left")
        .with_columns((pl.col("n").fill_null(0) > 0).alias("alerted"))
    )
    manifest = pl.read_parquet(C.APPS_MANIFEST).select("app_id", "weight", "failure_evidence")
    apps = apps.join(manifest, on="app_id", how="left")
    if C.dataset() == "full":
        apps = apps.with_columns(pl.lit(1.0).alias("weight"))
    apps = apps.with_columns(pl.col("weight").fill_null(1.0), pl.col("failure_evidence").fill_null(False))
    r, a = pl.col("retried"), pl.col("alerted")
    tp = apps.filter(r & a).height
    fn = apps.filter(r & ~a).height
    fp = apps.filter(~r & a).height
    clean = apps.filter(~r).height
    fp_w = float(apps.filter(~r & a)["weight"].sum())
    clean_w = float(apps.filter(~r)["weight"].sum())
    # "False" alarms on apps that logged their own failure but were not retried
    fp_own = apps.filter(~r & a & pl.col("failure_evidence")).height
    fp_clean_w = float(apps.filter(~r & a & ~pl.col("failure_evidence"))["weight"].sum())
    return {
        "retried_apps": tp + fn, "clean_apps": clean, "clean_apps_represented": round(clean_w),
        "tp": tp, "fn": fn, "fp": fp, "fp_weighted": round(fp_w, 1),
        "fp_logged_own_failure": fp_own, "fp_no_failure_evidence_weighted": round(fp_clean_w, 1),
        "recall": tp / max(tp + fn, 1),
        "false_alarm_rate": fp_w / max(clean_w, 1e-9),
        "precision": tp / max(tp + fp_w, 1e-9),
    }


def detector_table(scores: pl.DataFrame, alerts: pl.DataFrame) -> pl.DataFrame:
    active = scores.filter(pl.col("n_events") > 0)
    rows = []
    for col, name in DETECTORS:
        part = alerts.filter(pl.col("detectors_fired").list.contains(name))
        alone = alerts.filter(pl.col("detectors_fired") == [name])
        rows.append({
            "detector": name, "flags": DETECTOR_MEANING[name],
            "windows_hit": int(active[col].sum()), "hit_rate": f"{active[col].mean():.1%}",
            "in_alerts": part.height, "raises_alone": alone.height,
            "apps": part["app_id"].n_unique(),
        })
    return pl.DataFrame(rows)


def main() -> None:
    out = C.out_dir()
    scores = pl.read_parquet(out / "scores.parquet")
    anoms = pl.read_parquet(out / "anomalies.parquet")
    alerts = anoms.filter(pl.col("is_anomaly"))
    ds = dataset_stats()
    lead, lead_s = early_warning(alerts)
    val = validation(alerts)
    filt = json.loads(C.FILTER_REPORT.read_text(encoding="utf-8")) if C.FILTER_REPORT.exists() else None

    # a dataset-level claim: use the full-data run when it exists (the filtered set is enriched with failures)
    full_scores = PROC / "full" / "scores.parquet"
    life_src = pl.read_parquet(full_scores) if full_scores.exists() else scores
    win_err = life_src.filter(pl.col("n_error") + pl.col("n_warn") > 0).height
    win_bad = life_src.filter(pl.col("n_bad") > 0).height
    lifecycle_share = 1 - win_bad / max(win_err, 1)

    t = pl.read_parquet(PROC / "templates.parquet")
    top_bad = (
        t.filter(pl.col("severity") != "INFO")
        .filter(~pl.col("template").str.contains("disassociated! Shutting down|driver disconnected|RECEIVED SIGNAL"))
        .sort("n", descending=True).head(12)
        .select("template_id", "severity", pl.col("n").alias("events"), pl.col("n_apps").alias("apps"),
                pl.col("template").str.slice(0, 110))
    )
    high = alerts.filter(pl.col("severity") == "High")
    hosts = (
        high.group_by("host").agg(pl.len().alias("high_alerts"), pl.col("app_id").n_unique().alias("apps"))
        .sort("high_alerts", descending=True).head(8)
    )
    comps = (
        alerts.select(pl.col("evidence").list.first().str.extract(r"^\S+ \S+ ([^:]+):", 1).alias("component"))
        .drop_nulls().group_by("component").len().sort("len", descending=True).head(8)
        .rename({"len": "alerts"})
    )
    families = alerts.group_by(pl.col("rule_family").fill_null("(no rule: L2-L5 only)")).agg(
        pl.len().alias("alert_windows"), pl.col("app_id").n_unique().alias("apps")
    ).sort("alert_windows", descending=True)
    det = detector_table(scores, alerts)
    combos = alerts.group_by(pl.col("detectors_fired").list.join(" + ").alias("detectors")).agg(
        pl.len().alias("alert_windows")).sort("alert_windows", descending=True).head(8)
    first_sig = lead.filter(pl.col("first_signal").is_not_null()).group_by("first_signal").agg(
        pl.len().alias("failed_attempts"), pl.col("lead_min").median().round(1).alias("median_lead_min")
    ).sort("failed_attempts", descending=True)
    top_alerts = alerts.sort(["score", "window"], descending=[True, False]).unique("app_id", keep="first").head(10).select(
        "app_id", pl.col("window").dt.strftime("%Y-%m-%d %H:%M").alias("window"), "host", "severity",
        pl.col("score").round(2), pl.col("detectors_fired").list.join("+").alias("detectors"),
        pl.col("rule_family").fill_null("-"), pl.col("top_metrics").fill_null("-"),
        pl.col("evidence").list.first().str.slice(0, 110).alias("evidence"),
    )

    lines = [
        "# LogPulse: Day 1 findings (Spark, loghub)",
        f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m logpulse.pipeline` "
        f"on the **{C.dataset()}** dataset. Why each model was chosen: [MODEL_CHOICES.md](../docs/MODEL_CHOICES.md)._",
        "",
        "## 1. How we explored the logs",
        f"- **{ds['raw_lines']:,} raw lines** in {ds['apps']} applications, {ds['containers']:,} YARN containers, "
        f"{ds['hosts']} hosts, {ds['start']:%Y-%m-%d} to {ds['end']:%Y-%m-%d}.",
        f"- Parsed into **{ds['events']:,} events** ({ds['errors']:,} ERROR, {ds['warns']:,} WARN, "
        f"{ds['with_stacktrace']:,} with a stack trace). About 5.6M non-log lines were application stdout and were "
        "dropped; JVM crash lines and YARN exit-code diagnostics are kept attached to their event.",
        f"- Masking variable tokens and running Drain3 on the unique masked strings gives **{ds['templates']} templates** "
        f"({ds['warn_error_templates']} WARN/ERROR). Parser grouping accuracy on the loghub Spark_2k ground truth: **1.000**.",
        f"- Windowed into 1-minute container windows: **{scores.height:,} container-minutes** in this run, with "
        "metrics recovered from the log text (task latency from TID pairs, storage memory, broadcast / "
        "shuffle-fetch / Python-worker latency).",
        "",
    ]
    if filt:
        f_full, f_kept = filt["full"], filt["filtered"]
        strata = pl.DataFrame(filt["strata"]).select(
            "stratum", "apps", "kept", pl.col("events").alias("events_before"),
            pl.col("events_kept").alias("events_of_kept_apps"), "weight")
        dropped = pl.DataFrame({"signal": list(filt["rows_dropped_by_template_all_apps"]),
                                "rows_dropped": list(filt["rows_dropped_by_template_all_apps"].values())})
        lines += [
            "## 2. Filtering the data (smaller set for the rest of the pipeline)",
            f"- **{f_full['events']:,} → {f_kept['events']:,} events** "
            f"({1 - f_kept['events'] / f_full['events']:.0%} fewer), {f_full['size_mb']} MB → {f_kept['size_mb']} MB, "
            f"{f_full['apps']} → {f_kept['apps']} apps, {f_full['containers']:,} → {f_kept['containers']:,} containers. "
            f"From the {ds['raw_lines']:,} raw lines that is a {1 - f_kept['events'] / ds['raw_lines']:.0%} cut.",
            "- **Rows:** 7 INFO templates that repeat once per task or cached block and carry no metric or failure "
            "meaning are dropped; their per-minute counts are kept, so features stay exact. A WARN/ERROR row or a row "
            f"with a stack trace is never dropped (all WARN/ERROR rows of kept apps kept: **{filt['warn_error_kept_in_kept_apps']}**).",
            "- **Apps:** every app with failure evidence is kept; clean apps are a seeded 25% sample per size band. "
            "Each kept clean app stands for `weight` apps when false alarms are counted.",
            "- **Check:** features built from the filtered table are identical (all columns, all windows) to "
            "features built from the full table for the same apps (`tests/test_filter.py`).",
            "",
            _md(strata),
            "",
            _md(dropped),
            "",
        ]
    lines += [
        "## 3. Key patterns",
        f"- **Most WARN/ERROR lines are normal.** {lifecycle_share:.0%} of windows that contain WARN/ERROR only hold "
        "lifecycle messages (`Driver ... disassociated! Shutting down`, `driver disconnected`, `RECEIVED SIGNAL 15`). "
        "Spark 1.x executors log these on every normal exit. We treat them as lifecycle, not alerts.",
        f"- **Chronic clock skew:** in {ds['apps_with_launch_fail']} of {ds['apps']} apps the driver failed to start "
        "an executor (`Exception in thread \"ContainerLauncher\"`, `This token is expired`, `System times on machines "
        f"may be out of sync`). Those apps fail *less* often ({ds['launch_fail_app_fail_rate']:.0%}) than the rest "
        f"({ds['other_app_fail_rate']:.0%}), so it predicts nothing: it is a cluster-health finding (sync NTP), "
        "counted but never alerted on by itself. Real executor JVM crashes (`Exception in thread \"main\"`) are rare: "
        f"{ds['apps_with_executor_crash']} apps.",
        "- **Spark 1.6 logging quirk:** in `Block ... stored ... (estimated size X, free Y)` the *free* field is really "
        "cumulative *used* storage memory (the 2015 Spark 1.4 cluster logs true free memory). We detect the meaning per container.",
        "- **Storage memory never fills** (peak about 70% of capacity), yet containers are killed for exceeding memory. "
        "The memory pressure is container-level (JVM overhead and Python workers), so the fix is "
        "`spark.yarn.executor.memoryOverhead`, not more storage memory.",
        "",
        "Top real WARN/ERROR templates (lifecycle removed):",
        "",
        _md(top_bad),
        "",
        "## 4. Anomalies detected (five layered detectors)",
        f"- **{alerts.height:,} alert windows** in {alerts['container_id'].n_unique()} containers and "
        f"{alerts['app_id'].n_unique()} apps: "
        + ", ".join(f"{r['severity']} {r['count']}" for r in alerts["severity"].value_counts().sort("count", descending=True).iter_rows(named=True))
        + ".",
        f"- Suppressed as normal: {anoms.filter(~pl.col('is_anomaly')).height:,} windows "
        "(lifecycle WARN/ERROR, load spikes without error or latency change, single-detector hits).",
        "- Alert = an L1 rule or an L5 silent exit, or 2 of {L2, L3, L4} in the same minute, or L2 in 2 of the last 3 minutes.",
        "",
        _md(det),
        "",
        "Alerts by the detectors that fired:",
        "",
        _md(combos),
        "",
        "By failure family:",
        "",
        _md(families),
        "",
        "Hosts with the most High alerts:",
        "",
        _md(hosts),
        "",
        "Components in alert evidence:",
        "",
        _md(comps),
        "",
        "Highest-scoring alert per app (top 10):",
        "",
        _md(top_alerts),
        "",
        "## 5. Early signals that indicate risk",
        f"**{lead_s['failed_attempts']} failed attempts** ({lead_s['explicit_failures']} log `Final app status: FAILED` "
        "or a nonzero exit; the rest are attempt 1 of an app YARN retried). The failure time is the first terminal "
        "event. Only alerts in an earlier minute count, the terminal event itself never counts, and lead time runs "
        "from the moment the alert could be raised (end of its minute).",
        "",
        f"- Warned before the failure in **{lead_s['warned_before_failure']} of {lead_s['failed_attempts']}** attempts.",
        f"- Median lead time **{(lead_s['median_lead_min'] or 0):.1f} min** (p75 {(lead_s['p75_lead_min'] or 0):.1f} min); "
        f"**{lead_s['warned_5min_ahead']}** warned 5+ min ahead. First High alert: median "
        f"{(lead_s['median_lead_high_min'] or 0):.1f} min ahead.",
        "- Most first warnings are executor-level trouble (lost executors, shuffle-fetch failures, memory kills, "
        "executors going silent) that comes before the whole application dies. That is the signal to predict from on Day 2.",
        "",
        "Which signal fired first:",
        "",
        _md(first_sig),
        "",
        "## 6. Validation (app level, label not used for detection)",
        f"- Retried (failed) apps with an alert: **{val['tp']} / {val['retried_apps']}** (recall {_pct(val['recall'])}).",
        f"- Clean apps with an alert: **{val['fp']} / {val['clean_apps']}**"
        + (f" in the sample, standing for {val['fp_weighted']} of {val['clean_apps_represented']} clean apps"
           if C.dataset() == "filtered" else "")
        + f". False-alarm rate **{_pct(val['false_alarm_rate'])}**, precision **{_pct(val['precision'])}**"
        + (" (re-weighted to all 194 apps)." if C.dataset() == "filtered" else "."),
        f"- Of those alerted \"clean\" apps, **{val['fp_logged_own_failure']}** logged their own failure "
        "(`Final app status: FAILED`, an executor JVM crash or a failed container) but YARN did not retry them, so "
        "the retry label misses them; "
        f"**{val['fp_no_failure_evidence_weighted']:g}** show no failure evidence at all"
        + (" (weighted)." if C.dataset() == "filtered" else ".")
        + " The retry label is used because it is independent of every detector; it under-counts failures.",
        "",
    ]
    full_json = PROC / "full" / "findings.json"
    if C.dataset() == "filtered" and full_json.exists():
        fj = json.loads(full_json.read_text(encoding="utf-8"))
        fv, fe = fj["validation"], fj["early_warning"]
        cmp_rows = [
            ("events processed", f"{fj.get('events_processed', 0):,}", f"{filt['filtered']['events']:,}" if filt else "-"),
            ("events file (MB)", str(filt["full"]["size_mb"]) if filt else "-", str(filt["filtered"]["size_mb"]) if filt else "-"),
            ("apps", str(fv["retried_apps"] + fv["clean_apps"]), str(val["retried_apps"] + val["clean_apps"])),
            ("alert windows", f"{fj['alert_windows']:,}", f"{alerts.height:,}"),
            ("recall (retried apps)", _pct(fv["recall"]), _pct(val["recall"])),
            ("false-alarm rate (clean apps)", _pct(fv["false_alarm_rate"]), _pct(val["false_alarm_rate"])),
            ("precision", _pct(fv["precision"]), _pct(val["precision"])),
            ("failed attempts warned", f"{fe['warned_before_failure']} / {fe['failed_attempts']}",
             f"{lead_s['warned_before_failure']} / {lead_s['failed_attempts']}"),
            ("median lead (min)", f"{(fe['median_lead_min'] or 0):.1f}", f"{(lead_s['median_lead_min'] or 0):.1f}"),
        ]
        lines += [
            "## 7. Does the filter cost accuracy? (same code, full vs filtered data)",
            "",
            _md(pl.DataFrame(cmp_rows, schema=["metric", "full data", "filtered data"], orient="row")),
            "",
            f"- Recall and early warning are unchanged: every failed app is kept. On the full data "
            f"{fv.get('fp_no_failure_evidence_weighted', 0):g} alerted apps show no failure evidence at all; the 25% "
            f"clean sample holds {val['fp_no_failure_evidence_weighted']:g} of them (weighted), so the filtered "
            "false-alarm rate is a sampling estimate and can be off by a few apps. Quote the full-data row for false alarms.",
            "",
        ]
    lines += [
        "## Into Day 2",
        "- Link driver-side kill messages (`Lost executor N on host`) to the executor's container for per-executor labels.",
        "- Correlate alerts across containers and hosts into incidents; rank the root cause.",
        "- Train the failure predictor on the pre-failure windows (split by app); report lead time against this Day 1 baseline.",
    ]
    report = C.report_path()
    report.parent.mkdir(exist_ok=True)
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    out_json = {
        "dataset_name": C.dataset(), "dataset": {k: str(v) for k, v in ds.items()},
        "events_processed": pl.scan_parquet(C.events_path()).select(pl.len()).collect().item(),
        "alert_windows": alerts.height, "early_warning": lead_s, "validation": val,
        "lifecycle_share": lifecycle_share, "detectors": det.to_dicts(), "filter": filt,
    }
    (out / "findings.json").write_text(json.dumps(out_json, indent=2, default=str), encoding="utf-8")
    print(f"wrote {report} | early warning: {lead_s} | validation: {val}")


if __name__ == "__main__":
    main()
