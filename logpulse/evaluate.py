"""Evaluation: the Day 2 checkpoint report and the scorecard (roadmap 5 and 6).

Collects what every agent measured, labels each number as coming from real
data or from planted faults, and writes three real failures up as case
studies. Nothing here is tuned; it only reads the agents' outputs.

`python -m logpulse.evaluate` -> reports/day2_findings.md, reports/scorecard.md,
scorecard.json (in the dataset's output folder)
"""
from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import polars as pl

from logpulse import config as C
from logpulse.correlate import LAG_MIN, MIN_LIFT, MIN_SUPPORT
from logpulse.predict import HIGH, MAIN_H, MEDIUM

ROOT = Path(__file__).resolve().parent.parent
SAMPLE = ROOT / "data/sample/Spark_2k.log"
INJECT = ROOT / "data/inject_sandbox/results.json"
INJECT_RCA = ROOT / "data/inject_rca_sandbox/results.json"


def _md(df: pl.DataFrame) -> str:
    rows = ["| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    for r in df.iter_rows():
        rows.append("| " + " | ".join("" if v is None else (", ".join(map(str, v)) if isinstance(v, list) else str(v))
                                      .replace("|", "\\|").replace("\n", " ") for v in r) + " |")
    return "\n".join(rows)


def _pct(x) -> str:
    return "n/a" if x is None else f"{x:.0%}"


def _f(x, d=2) -> str:
    return "n/a" if x is None else f"{x:.{d}f}"


def _json(p: Path) -> dict | None:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def parser_accuracy() -> float | None:
    if not SAMPLE.exists():
        return None
    from logpulse.parse import grouping_accuracy, mine_templates, parse_file

    ev = parse_file(SAMPLE)
    u = ev.select("masked", "clean_text").unique("masked")
    ev = ev.join(mine_templates(u["masked"].to_list(), u["clean_text"].to_list()), on="masked", how="left")
    truth = pl.read_csv(SAMPLE.with_name("Spark_2k.log_structured.csv"))["EventId"].to_list()
    return grouping_accuracy(truth, ev["template_id"].to_list())


# ------------------------------------------------------------------ case studies

def case_studies(out: Path) -> list[dict]:
    inc = pl.read_parquet(out / "incidents.parquet")
    pred = pl.read_parquet(out / "predictions.parquet")
    rec = pl.read_parquet(out / "recommendations.parquet").filter(pl.col("rank") == 1)
    alerts = pl.read_parquet(out / "alerts_enriched.parquet")
    failed = (pred.filter(pl.col("fail_time").is_not_null())
              .group_by("app_id", "attempt").agg(pl.col("risk10").max().alias("peak"), pl.col("fail_time").first()))
    types = inc.group_by("app_id", "attempt").agg(pl.col("root_type").unique().alias("all_types"),
                                                  pl.col("start").min().alias("first_incident"))
    f = failed.join(types, on=["app_id", "attempt"], how="left").sort("peak", descending=True)
    picks, used = [], set()

    def pick(cond, label):
        for r in f.filter(cond).iter_rows(named=True):
            if r["app_id"] not in used:
                used.add(r["app_id"])
                picks.append({**r, "label": label})
                return

    pick(pl.col("all_types").list.contains("mem_kill"), "YARN memory kills before the failure")
    pick(pl.col("all_types").list.contains("fetch_fail") | pl.col("all_types").list.contains("exec_lost"),
         "Lost executors and shuffle fetch failures cascade")
    pick(pl.col("first_incident").is_null() | (pl.col("first_incident") >= pl.col("fail_time").dt.truncate("1m")),
         "No alert before the failure")

    cases = []
    for p in picks:
        a, att = p["app_id"], p["attempt"]
        pr = pred.filter((pl.col("app_id") == a) & (pl.col("attempt") == att)).sort("window")
        first_med = pr.filter(pl.col("risk10") >= MEDIUM)["t_pred"].min()
        first_high = pr.filter(pl.col("risk10") >= HIGH)["t_pred"].min()
        ii = inc.filter((pl.col("app_id") == a) & (pl.col("attempt") == att)).sort("start")
        rr = rec.filter((pl.col("app_id") == a) & (pl.col("attempt") == att)).sort("start")
        al = alerts.filter((pl.col("app_id") == a) & (pl.col("attempt") == att))
        timeline = [{"time": r["start"], "event": f"incident: {r['root_type']} ({r['scope']}: {r['target']})",
                     "evidence": (r["root_evidence"] or "")[:160]} for r in ii.iter_rows(named=True)]
        if first_med is not None:
            timeline.append({"time": first_med, "event": f"risk crosses Medium ({MEDIUM:.0%})", "evidence": ""})
        if first_high is not None:
            timeline.append({"time": first_high, "event": f"risk crosses High ({HIGH:.0%})", "evidence": ""})
        timeline.append({"time": p["fail_time"], "event": "FAILURE (attempt ends with an error)", "evidence": ""})
        timeline.sort(key=lambda x: x["time"])
        peak_row = pr.sort("risk10", descending=True).row(0, named=True) if pr.height else None
        cases.append({
            "label": p["label"], "app_id": a, "attempt": att, "fail_time": p["fail_time"],
            "alerts": al.height, "incidents": ii.height, "hosts": al["host"].drop_nulls().n_unique(),
            "peak_risk": p["peak"], "peak_reasons": peak_row["reasons"] if peak_row else [],
            "lead_medium_min": (p["fail_time"] - first_med).total_seconds() / 60 if first_med else None,
            "lead_high_min": (p["fail_time"] - first_high).total_seconds() / 60 if first_high else None,
            "timeline": timeline,
            "recommendation": rr.row(-1, named=True) if rr.height else None,
        })
    return cases


def case_md(c: dict) -> str:
    tl = pl.DataFrame([{"time": t["time"].strftime("%Y-%m-%d %H:%M:%S"), "event": t["event"],
                        "evidence": t["evidence"]} for t in c["timeline"]])
    s = [f"### {c['label']}: `{c['app_id']}` attempt {c['attempt']}", "",
         f"{c['alerts']} alert window(s) in {c['incidents']} incident(s) on {c['hosts']} host(s). Peak {MAIN_H}-min risk "
         f"**{_pct(c['peak_risk'])}**"
         + (f", Medium **{c['lead_medium_min']:.1f} min** before the failure" if c["lead_medium_min"] else "")
         + (f", High **{c['lead_high_min']:.1f} min** before" if c["lead_high_min"] else "") + ".", ""]
    if c["label"] == "No alert before the failure":
        s += ["The detectors saw nothing before the application exited with an error. "
              + ("Only the predictor's risk rose, from slow-running signs rather than errors; " if c["lead_medium_min"]
                 else "The predictor stayed low too; ")
              + "failures like this one come from the application's own code and are the limit of log-based "
              "prediction.", ""]
    if c["peak_reasons"]:
        s += ["Reasons at peak risk (TreeSHAP): " + "; ".join(c["peak_reasons"]), ""]
    s += [_md(tl), ""]
    r = c["recommendation"]
    if r:
        eta = f"; past incidents with this pattern resolved in a median {r['eta_min']:.0f} min (n={r['eta_n']})" \
            if r["eta_min"] is not None else ""
        s += [f"**Recommended:** {r['title']} (confidence {r['confidence']:.2f}{eta})", ""]
        s += [f"- {x}" for x in r["actions"]] + [""]
    return "\n".join(s)


# ------------------------------------------------------------------ report

def main() -> None:
    out = C.out_dir()
    d1 = _json(out / "findings.json") or {}
    d1_full = _json(C.PROC / "full/findings.json")
    pm = _json(out / "predictor_metrics.json") or {}
    inj = _json(INJECT)
    rca = _json(INJECT_RCA)
    inc = pl.read_parquet(out / "incidents.parquet")
    edges = pl.read_parquet(out / "leadlag_edges.parquet")
    rec = pl.read_parquet(out / "recommendations.parquet")
    anomalies = pl.read_parquet(out / "anomalies.parquet")
    ga = parser_accuracy()

    h = pm.get("horizons", {}).get(str(MAIN_H)) or pm.get("horizons", {}).get(MAIN_H) or {}
    h5 = pm.get("horizons", {}).get("5") or {}
    lgb, lr, day1 = h.get("lightgbm", {}), h.get("logistic_regression", {}), h.get("day1_ensemble", {})
    tiers = h.get("tiers", {})
    med, high = tiers.get("Medium+", {}), tiers.get("High", {})
    v = d1.get("validation", {})
    vf = (d1_full or {}).get("validation", {})
    ew = d1.get("early_warning", {})
    prec, recall = v.get("precision"), v.get("recall")
    f1 = 2 * prec * recall / (prec + recall) if prec and recall else None
    # normal spike vs real anomaly: the busiest 1% of minutes (per role) with no WARN/ERROR and no failure line
    sc_ = pl.read_parquet(out / "scores.parquet", columns=["is_driver", "n_events", "n_bad", "rule_score", "is_anomaly"])
    act = sc_.filter(pl.col("n_events") > 0)
    act = act.join(act.group_by("is_driver").agg(pl.col("n_events").quantile(0.99).alias("p99")), on="is_driver")
    busy = act.filter((pl.col("n_events") >= pl.col("p99")) & (pl.col("n_bad") == 0) & (pl.col("rule_score") == 0))
    spikes = f"{int(busy['is_anomaly'].sum())} of {busy.height} alerted"
    lifecycle = anomalies.filter(pl.col("normal_reason").str.starts_with("normal: lifecycle")).height

    score = [
        ("Parser grouping accuracy (loghub Spark_2k ground truth)", _f(ga, 3), "real, labelled"),
        ("Detection recall, app level (YARN-retried apps)", f"{_pct(recall)} ({v.get('tp')}/{v.get('retried_apps')})",
         "real, independent label"),
        ("Detection precision / F1, app level", f"{_pct(prec)} / {_f(f1)}", "real (filtered sample, weighted)"),
        ("False-alarm rate, clean apps (full data)", _pct(vf.get("false_alarm_rate")) if vf else "n/a", "real"),
        ("Failed attempts warned before failure / median lead",
         f"{ew.get('warned_before_failure')}/{ew.get('failed_attempts')}, {_f(ew.get('median_lead_min'), 1)} min",
         "real"),
        (f"Predictor PR-AUC, fail within {MAIN_H} min (LightGBM / logistic / Day 1 score / base rate)",
         f"{_f(lgb.get('pr_auc'))} / {_f(lr.get('pr_auc'))} / {_f(day1.get('pr_auc'))} / {_f(h.get('base_rate'))}",
         "real, out-of-fold by app"),
        ("Predictor recall at 80% precision (window level)", _pct(lgb.get("recall_at_p80")), "real, out-of-fold"),
        ("Medium+ risk tier: failed attempts warned / median lead / ≥ 5 min ahead",
         f"{med.get('warned')}/{med.get('failed_attempts')}, {_f(med.get('median_lead_min'), 1)} min, "
         f"{med.get('warned_5min_ahead')}", "real, out-of-fold"),
        ("Medium+ risk tier: false alarms per hour / clean attempts alerted",
         f"{_f(med.get('false_alarms_per_hour'))} / {_pct(med.get('false_alarm_attempt_rate'))}", "real, weighted"),
        ("High risk tier: warned / median lead / false alarms per hour",
         f"{high.get('warned')}/{high.get('failed_attempts')}, {_f(high.get('median_lead_min'), 1)} min, "
         f"{_f(high.get('false_alarms_per_hour'))}", "real, out-of-fold"),
        ("Planted faults caught (Day 1 harness, full / filtered data)",
         f"{inj['caught_full']}/{inj['planted']} / {inj['caught_reduced']}/{inj['planted']}" if inj else "not run",
         "injected"),
        ("Root-cause top-1 accuracy (planted host cascades + single-executor controls)",
         f"{rca['top1_correct']}/{rca['planted']} ({_pct(rca['top1_accuracy'])})" if rca else "not run", "injected"),
        ("Normal volume spikes (busiest 1% of minutes, no WARN/ERROR) that raised an alert", spikes, "real"),
        ("Lifecycle WARN/ERROR minutes suppressed (normal executor exit)", f"{lifecycle} windows", "real"),
    ]
    sc = pl.DataFrame(score, schema=["metric", "value", "source"], orient="row")
    (out / "scorecard.json").write_text(json.dumps({"generated": datetime.now().isoformat(timespec="minutes"),
                                                    "rows": sc.to_dicts()}, indent=1), encoding="utf-8")
    Path("reports").mkdir(exist_ok=True)
    stamp = f"_Generated {datetime.now():%Y-%m-%d %H:%M} by `python -m logpulse.evaluate` on the {C.dataset()} dataset._"
    Path("reports/scorecard.md").write_text(
        "# LogPulse scorecard\n" + stamp + "\n\n" + _md(sc) +
        "\n\n**real** = measured on the loghub Spark logs; **injected** = faults planted in clean apps where the "
        "right answer is known. Predictor numbers are out-of-fold: every app is scored by a model trained without "
        "it. Clean apps carry their filter sample weight.\n", encoding="utf-8")

    # ---- Day 2 report
    scope = inc.group_by("scope", "scope_text").agg(pl.len().alias("incidents"),
                                                   pl.col("followed_by_failure").mean().round(2).alias("then_failed"))
    top_edges = (edges.filter("edge").sort("lift", descending=True).head(12)
                 .select(pl.col("a").alias("A"), pl.col("b").alias("B"), pl.col("p_b_given_a").round(2).alias("P(B|A)"),
                         pl.col("base").round(3).alias("base rate"), pl.col("lift").round(1), pl.col("count_ab").alias("n")))
    pat = (rec.filter(pl.col("rank") == 1).group_by("title")
           .agg(pl.len().alias("incidents"), pl.col("eta_min").first().round(1).alias("median recovery (min)"),
                pl.col("pattern_replaced_rate").first().round(2).alias("replaced by new executor"),
                pl.col("pattern_failure_rate").first().round(2).alias("then failed"),
                pl.col("confidence").median().round(2).alias("median confidence"))
           .sort("incidents", descending=True))
    model_rows = pl.DataFrame([
        {"model": name, "PR-AUC": _f(m.get("pr_auc"), 3), "ROC-AUC": _f(m.get("roc_auc"), 3),
         "Brier": _f(m.get("brier"), 3), "recall @ 80% precision": _pct(m.get("recall_at_p80")),
         "timing AUC": _f((h.get("timing_auc") or {}).get(key), 3)}
        for name, key, m in (("LightGBM (calibrated)", "lightgbm", lgb),
                             ("Logistic regression", "logistic_regression", lr),
                             ("Day 1 ensemble score (max, last 10 min)", "day1_ensemble", day1))])
    abl = pl.DataFrame(h.get("ablation", [])).with_columns(pl.col("pr_auc").round(3), pl.col("timing_auc").round(3)) \
        if h.get("ablation") else pl.DataFrame()
    rel = pl.DataFrame(h.get("reliability", [])).with_columns(pl.col("mean_predicted").round(3), pl.col("observed").round(3)) \
        if h.get("reliability") else pl.DataFrame()
    feats = pl.DataFrame(h.get("top_features", [])[:10]).select("meaning", "group", pl.col("mean_abs_shap").round(3)) \
        if h.get("top_features") else pl.DataFrame()
    tier_rows = pl.DataFrame([
        {"alert at": f"{name} (p ≥ {t['threshold']:.2f})", "failed attempts warned": f"{t['warned']}/{t['failed_attempts']}",
         "median lead (min)": _f(t["median_lead_min"], 1), "warned ≥ 5 min ahead": t["warned_5min_ahead"],
         "clean attempts alerted": _pct(t["false_alarm_attempt_rate"]), "false alarms / hour": _f(t["false_alarms_per_hour"])}
        for name, t in (("High", high), ("Medium+", med)) if t])
    mf = pm.get("memory_forecast", {})
    cases = case_studies(out)
    n_failed = pm.get("failed_attempts")

    lines = [
        "# LogPulse Day 2: correlate, predict, recommend, advise", stamp, "",
        "Checkpoint question: *show the end-to-end working solution that correlates, predicts and recommends with "
        "clear evidence.* Every number below is computed by `python -m logpulse.pipeline` from the loghub Spark logs, "
        "on the filtered dataset (all failing apps, a weighted 25% sample of clean apps). Why each method was chosen: "
        "[docs/MODEL_CHOICES.md](../docs/MODEL_CHOICES.md). Scorecard: [scorecard.md](scorecard.md).", "",
        "## 1. The agents", "",
        "| agent | module | output |", "|---|---|---|",
        "| Correlation | `correlate.py`: enrich alerts, incidents, lead-lag graph, root cause | `alerts_enriched`, `incidents`, `leadlag_edges` |",
        "| Prediction | `predict.py`: attempt-minute features, LightGBM, calibration, TreeSHAP, memory forecast | `predictions`, `predictor_metrics.json`, `mem_forecast` |",
        "| Recommender | `recommend.py` + `runbook.yaml`: actions, confidence, measured recovery time | `recommendations` |",
        "| Blackboard | `blackboard.py`: read-only DuckDB of every output | `logpulse.duckdb` |",
        "| Advisor | `advisor.py`: Claude Tool Runner over the blackboard, rules fallback | answers in the dashboard |",
        "| Evaluation | `evaluate.py` + `inject_rca.py` | this report, `scorecard.md`, `injected_root_cause.md` |",
        "",
        "## 2. Correlate", "",
        f"{anomalies.filter('is_anomaly').height:,} alert windows become **{inc.height} incidents** in "
        f"{inc['app_id'].n_unique()} apps (alerts of one attempt less than 5 min apart). Each alert is enriched with its "
        "service (logging component), host, role, cluster start-up, dependency (HDFS, JVM memory, YARN, shuffle, driver "
        "RPC, Python worker) and the executors and hosts its failure lines blame.", "",
        "**Root-cause scope** (topology rules, roadmap 5.1):", "", _md(scope.sort("incidents", descending=True)), "",
        f"**Lead-lag graph.** Edge A → B when B follows A within {LAG_MIN} min at least {MIN_LIFT:.0f}× more often than "
        f"after a random minute, seen ≥ {MIN_SUPPORT} times. {edges.filter('edge').height} edges among "
        f"{len(set(edges.filter('edge')['a']) | set(edges.filter('edge')['b']))} alert types. Strongest:", "", _md(top_edges), "",
        "PageRank on the reversed graph ranks each type by how much it comes *before* others; root cause = earliest "
        "alert, weighted by that rank and by severity.", "",
    ]
    if rca:
        lines += [f"**Planted root causes:** {rca['top1_correct']}/{rca['planted']} correct "
                  f"({_pct(rca['top1_accuracy'])}): " + ", ".join(
                      f"{k} {b['top1_correct']}/{b['planted']}" for k, b in rca["by_scenario"].items())
                  + ". Details: [injected_root_cause.md](injected_root_cause.md).", ""]
    lines += [
        "## 3. Predict", "",
        f"Target: the application attempt fails within **{MAIN_H} minutes** (also 5). One row per attempt per minute "
        f"({pm.get('rows', 0):,} rows, {pm.get('attempts')} attempts, {n_failed} failed), features from the past only, "
        f"{pm.get('folds')}-fold split **by application**. Base rate {_pct(h.get('base_rate'))} "
        f"(5 min: {_pct(h5.get('base_rate'))}).", "",
        _md(model_rows), "",
        "*Timing AUC* is ROC-AUC inside failing attempts only: does risk rise as the failure approaches, rather than "
        "only telling failing jobs from clean ones?", "",
        "**Ablation** (same folds): which features carry the signal.", "", _md(abl) if abl.height else "", "",
        "Job context (volume, elapsed time, job size) adds nothing, so the model uses symptoms and hidden metrics only; "
        "every reason it gives is then a sign of trouble.", "",
        "**Operating points** (attempt level):", "", _md(tier_rows) if tier_rows.height else "", "",
        "**Calibration** (out-of-fold, weighted):", "", _md(rel) if rel.height else "", "",
        "**What drives risk** (mean |TreeSHAP|):", "", _md(feats) if feats.height else "", "",
        f"**The ceiling.** {pm.get('failed_without_prior_alert')} of {n_failed} failed attempts raised no alert at all "
        "before the failure line; most simply exit with an error (`User application exited with status 1`). No "
        "log-based model can warn about those from errors; case study 3 below is one.", "",
        "**Python worker latency is the top feature, and partly a job fingerprint.** Median p95 by phase: "
        + ", ".join(f"{k} {v:,.0f} ms" for k, v in sorted((pm.get("py_ms_p95_median_by_phase") or {}).items())
                    if v is not None)
        + ". It is high throughout failing PySpark jobs, not only just before the failure, so it says *this job is "
        "struggling* more than *it fails now*; the timing comes from the symptom features.", "",
        f"**Time-to-exhaustion.** A line through each executor's storage-memory % (last 5 readings) fired on "
        f"{mf.get('forecast_windows')} minutes of {mf.get('executors')} executors in {mf.get('apps')} apps; "
        f"{_pct(mf.get('app_failed_within_30m'))} of those were followed by an app failure within 30 min. Storage "
        f"memory never exceeded {_pct(mf.get('max_storage_memory_used_pct'))} of capacity: the memory kills in this "
        "data come from YARN's physical/virtual limit (off-heap, Python workers), which Spark 1.6 does not log, so the "
        "forecast is a supporting signal, not the main predictor.", "",
        "## 4. Recommend", "",
        "Each incident is matched against `runbook.yaml` (root type or scope 1.0, another type in the incident 0.7, "
        "text only 0.6, times the pattern's strength). **Confidence = match strength × predicted risk.** **Recovery "
        "time is measured**: minutes from incident start until YARN started a new executor for the app or the app "
        "ended, median over past incidents with the same top pattern.", "",
        _md(pat), "",
        "## 5. Advisor", "",
        "Claude (`claude-opus-5-5`) runs through the Anthropic SDK Tool Runner, in-process. Tools: `run_sql` "
        "(one read-only SELECT, 50 rows), `list_risky_apps`, `get_incident`, `get_evidence`. The DuckDB file is opened "
        "read-only with file and network access disabled and settings locked, so a query cannot write, read other "
        "files or re-enable access. Log text is passed as data. Without credentials or network it answers from the "
        "same tools with a rules-based template; demo answers can be cached (`python -m logpulse.advisor --precache`).",
        "",
        "## 6. Case studies (real failures)", "",
    ]
    lines += [case_md(c) for c in cases]
    lines += [
        "## 7. Caveats", "",
        "- **Weak labels.** A failure is a terminal failure line or a YARN retry; there is no ground truth in loghub.",
        "- **Detectors are fit on all data** (unsupervised, as on Day 1); their outputs are predictor features. The "
        "predictor itself is evaluated out-of-fold by application.",
        "- **Few failures.** About 100 failed attempts: confidence intervals on PR-AUC and lead times are wide.",
        "- **Recovery times** measure what YARN and Spark did in this cluster, not the effect of the recommended "
        "actions (the logs cannot show a fix that was never applied).",
        "- **Root-cause accuracy** comes from planted cascades; real incidents have no labelled cause.", "",
    ]
    Path("reports/day2_findings.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"[{C.dataset()}] wrote reports/day2_findings.md, reports/scorecard.md, {out / 'scorecard.json'}")
    print(sc)


if __name__ == "__main__":
    main()
