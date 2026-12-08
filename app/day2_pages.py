"""Day 2 pages of the LogPulse dashboard: risk & actions, root cause with the evidence drawer,
replay mode and the advisor chat. They reuse the design helpers of streamlit_app.py, which
calls bind(globals()) once those exist."""
from __future__ import annotations

import json
import time
from datetime import datetime, timedelta
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st
from plotly.subplots import make_subplots

from logpulse import config as C

# Bound from streamlit_app.py by bind(); listed so readers (and linters) know where they come from.
html = card_head = style = show = rgba = raw_lines = None
SURFACE = SURFACE_2 = BORDER = INK = INK_2 = INK_3 = GRID = VIOLET = TEAL = BLUE = MUTED = FONT = ""
STATUS: dict = {}
SEQ: list = []
SCORES: pl.DataFrame | None = None
_BOUND = ("html", "card_head", "style", "show", "rgba", "raw_lines", "SURFACE", "SURFACE_2", "BORDER", "INK",
          "INK_2", "INK_3", "GRID", "VIOLET", "TEAL", "BLUE", "MUTED", "FONT", "STATUS", "SEQ", "SCORES")

MEDIUM, HIGH = 0.4, 0.7
ALERT_COLS = ["app_id", "attempt", "container_id", "host", "executor_id", "is_driver", "window", "alert_at",
              "severity", "score", "atype", "service", "dependency", "key_line", "evidence", "incident_id",
              "task_s_p95", "mem_used_pct", "fetch_ms_p95", "bcast_ms_p95", "n_events", "n_bad"]


def bind(ns: dict) -> None:
    g = globals()
    for k in _BOUND:
        g[k] = ns[k]


# ---------------------------------------------------------------- data
def _files() -> list:
    out = C.out_dir()
    return [out / f"{n}.parquet" for n in ("incidents", "alerts_enriched", "leadlag_edges", "predictions",
                                            "recommendations", "mem_forecast")] + [out / "predictor_metrics.json"]


def stamp() -> tuple:
    return tuple(f.stat().st_mtime if f.exists() else 0.0 for f in _files())


@st.cache_data(show_spinner="Loading Day 2 outputs…")
def load(stamp: tuple) -> dict | None:
    out = C.out_dir()
    if not all(f.exists() for f in _files()):
        return None
    ms = pl.Datetime("ms")
    alerts = pl.read_parquet(out / "alerts_enriched.parquet")
    alerts = alerts.select([c for c in ALERT_COLS if c in alerts.columns]).with_columns(
        pl.col("window", "alert_at").cast(ms))
    inc = pl.read_parquet(out / "incidents.parquet").with_columns(
        pl.col("start", "end", "first_alert_at", "fail_time").cast(ms))
    pred = pl.read_parquet(out / "predictions.parquet").with_columns(pl.col("window", "t_pred", "fail_time").cast(ms))
    recs = pl.read_parquet(out / "recommendations.parquet").with_columns(pl.col("start").cast(ms))
    mf = pl.read_parquet(out / "mem_forecast.parquet").with_columns(pl.col("window").cast(ms))
    edges = pl.read_parquet(out / "leadlag_edges.parquet").filter("edge")
    metrics = json.loads((out / "predictor_metrics.json").read_text(encoding="utf-8"))
    return dict(alerts=alerts, inc=inc, pred=pred, recs=recs, mf=mf, edges=edges, metrics=metrics)


def _data() -> dict | None:
    d = load(stamp())
    if d is None:
        st.info("Day 2 outputs are missing. Run `uv run python -m logpulse.pipeline --from correlate`.")
    return d


@st.cache_data(show_spinner=False)
def attempts(stamp: tuple) -> pl.DataFrame:
    """One row per app attempt: peak risk and when it crossed Medium and High (before any failure)."""
    p = load(stamp)["pred"]
    peak = p.sort("risk10", descending=True).group_by("app_id", "attempt").first().select(
        "app_id", "attempt", pl.col("t_pred").alias("peak_at"), pl.col("reasons").alias("peak_reasons"))
    g = p.group_by("app_id", "attempt").agg(
        pl.col("risk10").max().alias("peak"), pl.col("fail_time").first(), pl.len().alias("minutes"),
        pl.col("t_pred").min().alias("t0"), pl.col("t_pred").max().alias("t1"),
        pl.col("t_pred").filter(pl.col("risk10") >= MEDIUM).min().alias("medium_at"),
        pl.col("t_pred").filter(pl.col("risk10") >= HIGH).min().alias("high_at"))
    lead = lambda c: ((pl.col("fail_time") - pl.col(c)).dt.total_seconds() / 60).alias(f"lead_{c[:-3]}")  # noqa: E731
    return (g.join(peak, on=["app_id", "attempt"])
            .with_columns(pl.col("fail_time").is_not_null().alias("failed"), lead("medium_at"), lead("high_at"))
            .with_columns(pl.when(pl.col("peak") >= HIGH).then(pl.lit("High"))
                          .when(pl.col("peak") >= MEDIUM).then(pl.lit("Medium")).otherwise(pl.lit("Low"))
                          .alias("tier")))


def short(app_id: str) -> str:
    return app_id.removeprefix("application_")


def nice(atype: str | None) -> str:
    return (atype or "–").replace("_", " ")


def chip(tier: str) -> str:
    c = STATUS.get(tier, INK_3)
    return (f"<span style='background:{rgba(c, .16)};color:{c};border:1px solid {rgba(c, .45)};padding:2px 10px;"
            f"border-radius:999px;font-size:.78rem;font-weight:650'>{tier}</span>")


def tier_of(p: float | None) -> str:
    return "–" if p is None else "High" if p >= HIGH else "Medium" if p >= MEDIUM else "Low"


def tiles(items: list[tuple[str, str, str, str]]) -> None:
    for col, (key, value, label, sub) in zip(st.columns(len(items)), items):
        with col.container(key=f"card-d2-{key}"):
            html(f"<div class='kpi-value'>{value}</div>"
                 f"<div class='kpi-label'><span class='dot' style='background:{VIOLET}'></span>{label}</div>"
                 f"<div class='kpi-sub'>{sub}</div>")


def esc(s) -> str:
    return str(s if s is not None else "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def reasons_html(reasons: list | None) -> str:
    if not reasons:
        return "<div class='card-sub'>No risk factors recorded for this minute.</div>"
    return "".join(f"<div class='kv'><span>{esc(r.rsplit(' (', 1)[0])}</span>"
                   f"<b>{esc(r.rsplit(' (', 1)[1].rstrip(')')) if ' (' in r else ''}</b></div>" for r in reasons)


def rec_html(r: dict, n_actions: int = 3) -> str:
    eta = (f"similar incidents recovered in a median of <b>{r['eta_min']:.1f} min</b> (n = {r['eta_n']})"
           if r.get("eta_min") is not None else "no past incidents with this pattern")
    acts = "".join(f"<li>{esc(a)}</li>" for a in (r.get("actions") or [])[:n_actions])
    return (f"<div class='card-title' style='font-size:.95rem'>{esc(r['title'])}</div>"
            f"<div class='card-sub'>confidence <b style='color:{INK}'>{r['confidence']:.0%}</b> · matched by "
            f"{esc(r['matched_by'])} · {eta}</div>"
            f"<ul class='prose' style='margin:6px 0 4px 1.1rem;padding:0'>{acts}</ul>")


# ---------------------------------------------------------------- page: risk & actions
def risk_actions() -> None:
    d = _data()
    if d is None:
        return
    att, m10 = attempts(stamp()), d["metrics"]["horizons"]["10"]
    med = m10["tiers"]["Medium+"]
    tiles([
        ("apps", f"{att['app_id'].n_unique()}", "Apps analysed", f"{att.height} attempts · {d['pred'].height:,} minutes"),
        ("inc", f"{d['inc'].height}", "Incidents", f"from {d['alerts'].height:,} alert windows"),
        ("high", f"{(att['tier'] == 'High').sum()}", "Attempts reaching High risk",
         f"{(att['tier'] == 'Medium').sum()} more peaked at Medium"),
        ("warned", f"{med['warned']}/{med['failed_attempts']}", "Failures warned at Medium+",
         f"median {med['median_lead_min']:.1f} min ahead · {med['false_alarms_per_hour']:.2f} false alarms/h"),
    ])

    last_inc = (d["inc"].sort("start").group_by("app_id", "attempt").last()
                .select("app_id", "attempt", "incident_id", "scope", "target", "root_type"))
    top_rec = d["recs"].filter(pl.col("rank") == 1).select("incident_id", "title", "confidence", "eta_min")
    tab = (att.join(last_inc, on=["app_id", "attempt"], how="left").join(top_rec, on="incident_id", how="left")
           .sort("peak", descending=True))
    view = tab.select(
        pl.col("app_id").str.strip_prefix("application_").alias("app"), "attempt",
        pl.col("peak").alias("peak risk"), "tier",
        pl.col("peak_reasons").list.head(2).list.eval(pl.element().str.replace(r" \([+-][0-9.]+\)$", ""))
        .list.join(" · ").alias("top reasons at peak"),
        pl.concat_str(pl.col("scope"), pl.lit(": "), pl.col("target")).alias("root cause"),
        pl.col("title").alias("recommended action"), "confidence",
        pl.col("eta_min").alias("typical recovery (min)"),
        pl.when(pl.col("failed")).then(pl.lit("failed")).otherwise(pl.lit("finished")).alias("outcome"),
    )
    with st.container(key="card-d2-risk"):
        card_head("Risk table with actions",
                  "Peak 10-minute failure risk per app attempt (out-of-fold, calibrated) · select a row for its "
                  "action plan. Outcome is shown because this is a historical replay.")
        ev = st.dataframe(
            view, hide_index=True, height=420, on_select="rerun", selection_mode="single-row", key="d2_risk_tbl",
            column_config={
                "peak risk": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1, width="small"),
                "confidence": st.column_config.NumberColumn(format="percent", width="small"),
                "typical recovery (min)": st.column_config.NumberColumn(format="%.1f", width="small"),
                "attempt": st.column_config.NumberColumn(width="small"),
                "top reasons at peak": st.column_config.TextColumn(width="large"),
            })
    rows = ev.selection.rows if ev and ev.selection else []
    sel = tab.row(rows[0] if rows else 0, named=True)
    recs = d["recs"].filter((pl.col("app_id") == sel["app_id"]) & (pl.col("attempt") == sel["attempt"])) \
        .sort(["start", "rank"])
    with st.container(key="card-d2-plan"):
        card_head(f"Action plan · {short(sel['app_id'])} attempt {sel['attempt']}",
                  f"peak risk {sel['peak']:.0%} at {sel['peak_at']:%m-%d %H:%M} · "
                  f"{recs['incident_id'].n_unique()} incident(s) · actions from runbook.yaml, ranked by confidence")
        c1, c2 = st.columns([1, 1.5], gap="large")
        with c1:
            html("<div class='mini-label'>Why the model flagged it (TreeSHAP, at peak)</div>"
                 + reasons_html(sel["peak_reasons"]))
        with c2:
            if recs.is_empty():
                html("<div class='card-sub'>No incident, so no recommendation.</div>")
            for r in recs.unique(["incident_id", "rank"], keep="first").sort("confidence", descending=True) \
                    .head(3).iter_rows(named=True):
                html(f"<div class='mini-label'>{esc(r['incident_id'])} · {esc(r['scope'])}: {esc(r['target'])}</div>"
                     + rec_html(r))


# ---------------------------------------------------------------- page: root cause + evidence drawer
def _incident_graph(inc: dict, edges: pl.DataFrame) -> go.Figure:
    rank = json.loads(inc["ranking"] or "[]")
    t0 = inc["start"]
    nodes = {}
    for r in rank:
        first = r.get("first")
        x = (datetime.fromisoformat(first) - t0).total_seconds() / 60 if first else 0.0
        nodes[r["atype"]] = dict(x=x, score=r.get("score", 0.3), host=r.get("host"), ev=r.get("evidence", ""))
    for t in inc["types"] or []:
        nodes.setdefault(t, dict(x=0.0, score=0.2, host=None, ev=""))
    order = sorted(nodes, key=lambda k: (nodes[k]["x"], -nodes[k]["score"]))
    for i, k in enumerate(order):
        nodes[k]["y"] = [0, 1, -1, 2, -2][i % 5]
    e = edges.filter(pl.col("a").is_in(list(nodes)) & pl.col("b").is_in(list(nodes)) & (pl.col("a") != pl.col("b")))
    fig = go.Figure()
    for r in e.iter_rows(named=True):
        a, b = nodes[r["a"]], nodes[r["b"]]
        if a["x"] > b["x"]:  # only edges that also ran forward in time in this incident
            continue
        fig.add_annotation(x=b["x"], y=b["y"], ax=a["x"], ay=a["y"], xref="x", yref="y", axref="x", ayref="y",
                           showarrow=True, arrowhead=3, arrowsize=1.2, arrowwidth=1.4, standoff=16, startstandoff=14,
                           arrowcolor=rgba(INK_3, .7), text="")
    root = inc["root_type"]
    fig.add_trace(go.Scatter(
        x=[nodes[k]["x"] for k in order], y=[nodes[k]["y"] for k in order], mode="markers+text",
        text=[nice(k) for k in order], textposition="bottom center", textfont=dict(color=INK_2, size=12),
        marker=dict(size=[18 + 22 * nodes[k]["score"] for k in order],
                    color=[STATUS["High"] if k == root else BLUE for k in order],
                    line=dict(color=[rgba(STATUS["High"], .35) if k == root else SURFACE for k in order], width=8)),
        customdata=[[nodes[k]["host"] or "", esc(nodes[k]["ev"])[:140]] for k in order],
        hovertemplate="<b>%{text}</b><br>first at +%{x:.0f} min · %{customdata[0]}<br>%{customdata[1]}<extra></extra>",
    ))
    style(fig, 300)
    xs = [nodes[k]["x"] for k in order]
    fig.update_xaxes(title=dict(text="minutes after the incident started", font=dict(color=INK_3, size=11)),
                     range=[min(xs) - 1, max(xs) + 1.5], showgrid=True, gridcolor=GRID)
    fig.update_yaxes(visible=False, range=[-2.9, 2.6])
    return fig


def _host_heat(inc: dict) -> go.Figure | None:
    lo, hi = inc["start"] - timedelta(minutes=5), inc["end"] + timedelta(minutes=5)
    s = SCORES.filter((pl.col("app_id") == inc["app_id"]) & pl.col("window").is_between(lo, hi))
    if s.is_empty():
        return None
    s = s.with_columns(pl.col("host").fill_null("unknown host"))
    piv = s.group_by("host", "window").agg(pl.col("score").max()).pivot(on="window", index="host", values="score")
    cols = sorted(c for c in piv.columns if c != "host")
    hit = set(inc["affected_hosts"] or [])
    piv = piv.with_columns(pl.col("host").is_in(list(hit)).alias("_hit")).sort(["_hit", "host"], descending=[True, False])
    target = inc["target"] if inc["scope"] == "host" else None
    ylab = [("▶ " if h == target else "") + h for h in piv["host"]]
    fig = go.Figure(go.Heatmap(
        z=piv.select(cols).to_numpy(), x=[c[11:16] if isinstance(c, str) else c for c in cols], y=ylab,
        colorscale=SEQ, zmin=0, zmax=1, xgap=1, ygap=1, hoverongaps=False,
        colorbar=dict(title=dict(text="score", font=dict(color=INK_2, size=11)), thickness=10, outlinewidth=0,
                      tickfont=dict(color=INK_3, size=10)),
        hovertemplate="%{y}<br>%{x}<br>max score %{z:.2f}<extra></extra>"))
    style(fig, min(110 + 22 * len(ylab), 420))
    fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(color=INK_2, size=11))
    fig.update_xaxes(type="category", tickfont=dict(color=INK_3, size=10))
    return fig


def evidence_drawer(alert: dict, pred: pl.DataFrame) -> None:
    w = alert["window"]
    with st.container(key="card-d2-drawer"):
        card_head(f"Evidence · {alert['container_id']}",
                  f"{alert['host'] or 'unknown host'} · {'driver' if alert['is_driver'] else 'executor'} · minute "
                  f"{w:%Y-%m-%d %H:%M} · {nice(alert['atype'])} · {alert['severity']} ({alert['score']:.2f})")
        c1, c2, c3 = st.columns([1.6, 0.8, 1], gap="large")
        with c1:
            html("<div class='mini-label'>Evidence lines picked by the detectors</div>")
            ev = alert.get("evidence") or [alert.get("key_line")]
            st.code("\n".join(str(x) for x in ev if x)[:3000] or "(none)", language=None, wrap_lines=True)
            raw = raw_lines(alert["container_id"], w, w + timedelta(minutes=1))
            if not raw.is_empty():
                html("<div class='mini-label'>All WARN/ERROR lines of that minute</div>")
                st.dataframe(raw, hide_index=True, height=min(38 + 35 * raw.height, 260))
        with c2:
            html("<div class='mini-label'>Metric window</div>" + "".join(
                f"<div class='kv'><span>{lab}</span><b>{fmt(alert.get(k))}</b></div>" for k, lab, fmt in (
                    ("n_events", "log lines", lambda v: "–" if v is None else f"{v:,}"),
                    ("n_bad", "WARN/ERROR lines", lambda v: "–" if v is None else f"{v:,}"),
                    ("task_s_p95", "task p95", lambda v: "–" if v is None else f"{v:.1f} s"),
                    ("mem_used_pct", "storage memory", lambda v: "–" if v is None else f"{v:.0%}"),
                    ("fetch_ms_p95", "shuffle fetch p95", lambda v: "–" if v is None else f"{v:,.0f} ms"),
                    ("bcast_ms_p95", "broadcast p95", lambda v: "–" if v is None else f"{v:,.0f} ms"))))
        with c3:
            p = pred.filter((pl.col("app_id") == alert["app_id"]) & (pl.col("attempt") == alert["attempt"])
                            & (pl.col("window") == w))
            if p.is_empty():
                html("<div class='mini-label'>Risk at this minute</div><div class='card-sub'>No prediction row "
                     "(the attempt had already failed, or this minute is outside it).</div>")
            else:
                r = p.row(0, named=True)
                html(f"<div class='mini-label'>10-min risk at this minute</div><div class='big'>{r['risk10']:.0%} "
                     f"<span class='unit'>{tier_of(r['risk10'])}</span></div>"
                     "<div class='mini-label'>SHAP features (log-odds contribution)</div>" + reasons_html(r["reasons"]))


def root_cause() -> None:
    d = _data()
    if d is None:
        return
    inc_all = d["inc"].with_columns(pl.col("scope").replace_strict(
        {"host": 0, "dependency": 1, "application": 2, "executor": 3, "driver": 4}, default=5).alias("_o")) \
        .sort(["_o", "n_alerts"], descending=[False, True])
    scopes = ["All", *[s for s in ("host", "dependency", "application", "executor", "driver")
                       if s in inc_all["scope"].to_list()]]
    with st.container(key="card-d2-incpick"):
        c1, c2 = st.columns([1.6, 2], vertical_alignment="bottom", gap="large")
        scope = c1.segmented_control("Scope", scopes, default="All", key="d2_scope") or "All"
        sub = inc_all if scope == "All" else inc_all.filter(pl.col("scope") == scope)
        labels = {r["incident_id"]: f"{r['incident_id']} · {r['scope']}: {r['target']} · {r['n_alerts']} alerts"
                  + (" · failed" if r["followed_by_failure"] else "") for r in sub.iter_rows(named=True)}
        iid = c2.selectbox("Incident", list(labels), format_func=labels.get, key="d2_inc")
    if iid is None:
        return
    inc = sub.filter(pl.col("incident_id") == iid).row(0, named=True)

    stats = [(chip("High") if inc["severity"] == "High" else chip(inc["severity"] or "Low"), "severity"),
             (f"{inc['scope']}", "scope"), (esc(inc["target"]), "target"), (nice(inc["root_type"]), "root alert type"),
             (f"{inc['n_containers']} / {inc['n_hosts']}", "containers / hosts"),
             (f"{inc['start']:%m-%d %H:%M}", "started"),
             (f"{inc['lead_min']:.1f} min" if inc["lead_min"] is not None else "–", "before the failure")]
    with st.container(key="card-d2-verdict"):
        html("<div class='stat-row'>" + "".join(
            f"<div class='stat'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for v, l in stats) + "</div>")
        html(f"<div class='prose' style='margin-top:10px'><b style='color:{INK}'>Why:</b> {esc(inc['why'])}. "
             f"<b style='color:{INK}'>Scope means:</b> {esc(inc['scope_text'])}.<br>"
             f"<b style='color:{INK}'>Root evidence</b> ({esc(inc['root_container'])} on {esc(inc['root_host'])}): "
             f"<code>{esc(inc['root_evidence'])[:300]}</code></div>")

    c1, c2 = st.columns([1.1, 1], gap="medium")
    with c1, st.container(key="card-d2-graph"):
        card_head("Incident graph", "Alert types of this incident placed by when they first fired; arrows are "
                  "lead-lag edges learned on all apps (lift ≥ 2) that also ran forward here; red = ranked root cause")
        show(_incident_graph(inc, d["edges"]))
    with c2, st.container(key="card-d2-heat"):
        card_head("Host × time", "Highest anomaly score per host per minute, incident ± 5 min; hit hosts on top"
                  + (", ▶ = blamed host" if inc["scope"] == "host" else ""))
        fig = _host_heat(inc)
        show(fig) if fig is not None else st.info("No scored minutes in this window.")

    rank = pl.DataFrame(json.loads(inc["ranking"] or "[]"))
    if not rank.is_empty():
        with st.container(key="card-d2-rank"):
            card_head("Root-cause ranking", "score = 0.5 × earliness + 0.3 × causal rank (PageRank) + 0.2 × severity")
            st.dataframe(rank.select("atype", "score", "early", "causal", "severity", "first", "host", "evidence"),
                         hide_index=True, column_config={
                             "score": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                             "evidence": st.column_config.TextColumn(width="large")})

    al = d["alerts"].filter(pl.col("incident_id") == iid).sort("window")
    with st.container(key="card-d2-alerts"):
        card_head(f"Alerts in this incident ({al.height})", "Select one to open its evidence drawer")
        ev = st.dataframe(
            al.select(pl.col("window").dt.strftime("%H:%M").alias("minute"),
                      pl.col("container_id").str.slice(-9).alias("container"), "host", "atype", "severity",
                      pl.col("score").round(2), "key_line"),
            hide_index=True, on_select="rerun", selection_mode="single-row", key="d2_alert_tbl",
            height=min(38 + 35 * al.height, 300), column_config={"key_line": st.column_config.TextColumn(width="large")})
    rows = ev.selection.rows if ev and ev.selection else []
    if al.height:
        evidence_drawer(al.row(rows[0] if rows else 0, named=True), d["pred"])


# ---------------------------------------------------------------- page: replay
def _frame(i: int, frames: list, p: pl.DataFrame, a: pl.DataFrame, inc: pl.DataFrame, recs: pl.DataFrame,
           mf: pl.DataFrame, fail, key: str) -> None:
    t = frames[i]
    seen = p.filter(pl.col("t_pred") <= t)
    now = seen.row(-1, named=True) if seen.height else None
    risk = now["risk10"] if now else None
    failed_now = fail is not None and t >= fail
    al = a.filter(pl.col("alert_at") <= t)

    # status strip
    tier = tier_of(risk)
    col = STATUS.get(tier, INK_3)
    first_med = seen.filter(pl.col("risk10") >= MEDIUM)["t_pred"].min()
    first_high = seen.filter(pl.col("risk10") >= HIGH)["t_pred"].min()
    if failed_now:
        lead = [f"Medium {(fail - first_med).total_seconds() / 60:.1f} min" if first_med else None,
                f"High {(fail - first_high).total_seconds() / 60:.1f} min" if first_high else None]
        lead = " · ".join(x for x in lead if x) or "no warning"
        banner = (f"<div style='background:{rgba(STATUS['High'], .14)};border:1px solid {rgba(STATUS['High'], .5)};"
                  f"border-radius:10px;padding:10px 14px;color:{INK}'><b style='color:{STATUS['High']}'>FAILURE</b> "
                  f"at {fail:%H:%M:%S}. First warning before it: <b>{lead}</b>.</div>")
    else:
        banner = ""
    with st.container(key=f"card-d2-rpstatus-{i}"):
        stats = [(f"<span style='color:{col}'>{risk:.0%}</span>" if risk is not None else "–", "risk of failing in 10 min"),
                 (chip(tier) if risk is not None else "–", "tier"), (f"{t:%H:%M}", "replay clock"),
                 (f"{al.height}", "alerts so far"),
                 (f"{inc.filter(pl.col('first_alert_at') <= t).height}", "incidents open")]
        html("<div class='stat-row'>" + "".join(
            f"<div class='stat'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for v, l in stats) + "</div>"
             + (f"<div style='margin-top:10px'>{banner}</div>" if banner else ""))

    # chart: risk so far, tier bands, alerts, failure
    t_end = (fail or frames[-1]) + timedelta(minutes=2)
    fig = make_subplots(rows=2, cols=1, shared_xaxes=True, row_heights=[0.8, 0.2], vertical_spacing=0.04)
    for lo, hi, name in ((MEDIUM, HIGH, "Medium"), (HIGH, 1.0, "High")):
        fig.add_hrect(y0=lo * 100, y1=hi * 100, fillcolor=rgba(STATUS[name], .08), line_width=0, row=1, col=1)
        fig.add_annotation(x=1, xref="x domain", y=lo * 100 + 3, yref="y", text=name, showarrow=False,
                           xanchor="right", font=dict(color=STATUS[name], size=11))
    if seen.height:
        fig.add_trace(go.Scatter(
            x=seen["t_pred"], y=seen["risk10"] * 100, mode="lines+markers", name="risk",
            line=dict(color=VIOLET, width=2.5, shape="spline", smoothing=0.4),
            marker=dict(size=6, color=VIOLET, line=dict(color=SURFACE, width=1.5)),
            fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[[0, rgba(VIOLET, 0)], [1, rgba(VIOLET, .35)]]),
            hovertemplate="%{x|%H:%M}<br>risk <b>%{y:.0f}%</b><extra></extra>"), row=1, col=1)
    if al.height:
        sev_y = {"High": 2, "Medium": 1, "Low": 0}
        fig.add_trace(go.Scatter(
            x=al["alert_at"], y=[sev_y.get(s, 0) for s in al["severity"]], mode="markers", name="alerts",
            marker=dict(symbol="triangle-up", size=11, color=[STATUS.get(s, INK_3) for s in al["severity"]],
                        line=dict(color=SURFACE, width=1)),
            customdata=al.select("container_id", "atype", pl.col("key_line").str.slice(0, 120)).rows(),
            hovertemplate="%{x|%H:%M}<br>%{customdata[1]} · %{customdata[0]}<br>%{customdata[2]}<extra></extra>"),
            row=2, col=1)
    fig.add_vline(x=t, line=dict(color=INK_2, width=1, dash="dot"))
    if failed_now:
        fig.add_vline(x=fail, line=dict(color=STATUS["High"], width=2))
        fig.add_annotation(x=fail, y=100, yref="y", text="failure", showarrow=False, xanchor="right", yanchor="top",
                           font=dict(color=STATUS["High"], size=12))
    style(fig, 360)
    fig.update_xaxes(range=[frames[0] - timedelta(minutes=1), t_end])
    fig.update_yaxes(range=[0, 100], ticksuffix="%", row=1, col=1)
    fig.update_yaxes(range=[-0.6, 2.6], tickvals=[0, 1, 2], ticktext=["Low", "Med", "High"], showgrid=False,
                     row=2, col=1)
    with st.container(key=f"card-d2-rpchart-{i}"):
        card_head("Risk of failing within 10 min, replayed minute by minute",
                  "Out-of-fold LightGBM risk known at each minute · triangles = alerts when they could be raised")
        st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, width="stretch", key=f"{key}_fig_{i}")

    c1, c2, c3 = st.columns(3, gap="medium")
    with c1, st.container(key=f"card-d2-rpwhy-{i}"):
        card_head("Why the risk is what it is", "TreeSHAP features at the replay clock")
        html(reasons_html(now["reasons"] if now else None))
    with c2, st.container(key=f"card-d2-rpalert-{i}"):
        card_head("Latest alert", "")
        if al.height:
            x = al.row(-1, named=True)
            html(f"<div class='card-sub'>{x['alert_at']:%H:%M} · {esc(x['container_id'])} · {esc(x['host'])} · "
                 f"{x['severity']}</div><div class='prose' style='margin-top:6px'><b style='color:{INK}'>"
                 f"{nice(x['atype'])}</b>: <code>{esc(x['key_line'])[:260]}</code></div>")
        else:
            html("<div class='card-sub'>No alert yet.</div>")
        m = mf.filter(pl.col("window") + timedelta(minutes=1) <= t)
        if m.height:
            y = m.row(-1, named=True)
            html(f"<div class='mini-label'>Memory forecast</div><div class='prose'>Executor {esc(y['executor_id'])} "
                 f"on {esc(y['host'])}: storage memory {y['mem_used_pct']:.0%}, rising "
                 f"{y['slope_per_min'] * 100:.1f} pt/min, full in about <b style='color:{INK}'>{y['eta_min']:.0f} min"
                 "</b></div>")
    with c3, st.container(key=f"card-d2-rprec-{i}"):
        card_head("Recommended action", "From runbook.yaml for the open incident")
        open_ids = inc.filter(pl.col("first_alert_at") <= t)["incident_id"].to_list()
        r = recs.filter(pl.col("incident_id").is_in(open_ids)).sort(["start", "rank"])
        if r.height:
            last = r.filter(pl.col("incident_id") == open_ids[-1]).row(0, named=True)
            html(rec_html({**last, "confidence": last["match_strength"] * (risk or 0)}, n_actions=2)
                 + "<div class='card-sub'>confidence = match strength × current risk</div>")
        else:
            html("<div class='card-sub'>Nothing to do yet.</div>")


def replay() -> None:
    d = _data()
    if d is None:
        return
    att = attempts(stamp()).sort(["failed", "lead_high", "peak"], descending=True, nulls_last=True)
    keys = [(r["app_id"], r["attempt"]) for r in att.iter_rows(named=True)]
    lab = {(r["app_id"], r["attempt"]): f"{short(r['app_id'])} · attempt {r['attempt']} · peak {r['peak']:.0%}"
           + (" · failed" if r["failed"] else " · finished") for r in att.iter_rows(named=True)}
    with st.container(key="card-d2-rppick"):
        c1, c2, c3 = st.columns([1.3, 3.2, 0.8], vertical_alignment="bottom", gap="medium")
        app, attempt = c1.selectbox("Application attempt", keys, format_func=lab.get, key="d2_rp_app")
        key = f"rp_{short(app)}_{attempt}"
        p = d["pred"].filter((pl.col("app_id") == app) & (pl.col("attempt") == attempt)).sort("t_pred")
        fail = p["fail_time"][0]
        frames = p["t_pred"].to_list() + ([fail + timedelta(seconds=30)] if fail is not None else [])
        names = [f"{t:%H:%M}" for t in frames[:-1]] + ([f"{frames[-1]:%H:%M} end"] if fail is None
                                                        else [f"{fail:%H:%M:%S} failure"])
        if f"{key}_next" in st.session_state:
            st.session_state[f"{key}_t"] = st.session_state.pop(f"{key}_next")
        i = c2.select_slider("Replay clock", options=list(range(len(frames))), format_func=lambda k: names[k],
                             key=f"{key}_t")
        play = c3.button("Play", icon=":material/play_arrow:", type="primary", width="stretch")
    a = d["alerts"].filter((pl.col("app_id") == app) & (pl.col("attempt") == attempt)).sort("alert_at")
    inc = d["inc"].filter((pl.col("app_id") == app) & (pl.col("attempt") == attempt)).sort("first_alert_at")
    recs = d["recs"].filter((pl.col("app_id") == app) & (pl.col("attempt") == attempt))
    mf = d["mf"].filter((pl.col("app_id") == app) & (pl.col("attempt") == attempt)).sort("window")
    stage = st.empty()
    if play:
        for k in range(0 if i >= len(frames) - 1 else i, len(frames)):
            with stage.container():
                _frame(k, frames, p, a, inc, recs, mf, fail, key)
            time.sleep(0.5)
        st.session_state[f"{key}_next"] = len(frames) - 1
        st.rerun()
    with stage.container():
        _frame(i, frames, p, a, inc, recs, mf, fail, key)


# ---------------------------------------------------------------- page: advisor
def advisor_chat() -> None:
    from logpulse import advisor as A

    chat = st.session_state.setdefault("d2_chat", [])
    with st.container(key="card-d2-advisor"):
        card_head("Advisor", "Groq or Gemini answers from retrieved incident data, risk and knowledge-base text; "
                  "Claude is the next fallback, then rules. Cached answers are reused.")
        cols = st.columns(len(A.DEMO_QUESTIONS))
        asked = None
        for n, (c, q) in enumerate(zip(cols, A.DEMO_QUESTIONS)):
            if c.button(q, width="stretch", key=f"d2_q_{n}"):
                asked = q
        if chat and st.button("Clear chat", icon=":material/delete_sweep:", key="d2_clear"):
            st.session_state["d2_chat"] = chat = []
    for m in chat:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("source"):
                st.caption(_source_text(m))
    q = st.chat_input("Ask about an app, an incident or the cluster…") or asked
    if q:
        with st.chat_message("user"):
            st.markdown(q)
        history = [{"role": m["role"], "content": m["content"]} for m in chat[-6:]]
        with st.chat_message("assistant"), st.spinner("Looking it up…"):
            r = A.ask(q, history=history)
            st.markdown(r["answer"])
            st.caption(_source_text(r))
        chat += [{"role": "user", "content": q}, {"role": "assistant", "content": r["answer"],
                                                  "source": r["source"], "seconds": r["seconds"]}]


def _source_text(m: dict) -> str:
    s = m["source"]
    if s.startswith(("groq:", "gemini:")):
        return f"{s} · {m['seconds']} s · grounded in retrieved incident data"
    if s == "claude":
        return f"Claude · {m['seconds']} s · grounded in tool calls"
    if s.startswith("cache"):
        return f"Cached answer {s.removeprefix('cache ')}"
    return "Rules fallback (no LLM call)"


# ---------------------------------------------------------------- page: reports
def reports(day1: str) -> None:
    texts = [("Day 1", day1), ("Day 2", "reports/day2_findings.md"), ("Scorecard", "reports/scorecard.md"),
             ("Planted root cause", "reports/injected_root_cause.md"), ("Planted faults", "reports/injected_faults.md")]
    tabs = st.tabs([t for t, _ in texts])
    for tab, (name, src) in zip(tabs, texts):
        with tab, st.container(key=f"card-report-{name.lower().replace(' ', '-')}"):
            if name == "Day 1":
                st.markdown(src)
                continue
            p = Path(src)  # streamlit_app.py runs from the project root
            st.markdown(p.read_text(encoding="utf-8") if p.exists() else f"_{src} not generated yet._")


# ---------------------------------------------------------------- page: agent workflow
@st.cache_data(show_spinner=False)
def _graph(stamp: float):
    import networkx as nx

    f = C.out_dir() / "evidence_graph.json"
    return nx.node_link_graph(json.loads(f.read_text(encoding="utf-8")), edges="edges") if f.exists() else None


def _evidence_fig(g, incident_id: str) -> go.Figure | None:
    from logpulse import evidence_graph as EG

    try:
        ex = EG.explain(g, incident_id)
    except KeyError:
        return None
    al = ex["alerts"]
    if not al:
        return None
    ctrs = list(dict.fromkeys(a["container"] or "?" for a in al))
    ts = [datetime.fromisoformat(str(a["at"])) for a in al]
    ys = [ctrs.index(a["container"] or "?") for a in al]
    first = al[0]
    fig = go.Figure(go.Scatter(x=ts, y=ys, mode="lines", line=dict(color=rgba(INK_3, .5), width=1.5), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=ts, y=ys, mode="markers", marker=dict(size=13, color=[STATUS["High"] if a is first else BLUE for a in al],
                                                line=dict(color=SURFACE, width=2)),
        customdata=[[a["atype"], esc(a["evidence"])[:140]] for a in al],
        hovertemplate="<b>%{customdata[0]}</b><br>%{x|%H:%M}<br>%{customdata[1]}<extra></extra>"))
    style(fig, 300)
    fig.update_yaxes(tickvals=list(range(len(ctrs))), ticktext=[c[-9:] for c in ctrs], gridcolor=GRID)
    fig.update_xaxes(gridcolor=GRID)
    return fig


def agent_workflow() -> None:
    from logpulse.agents import Store, run as run_agents

    d = _data()
    if d is None:
        return
    apps = d["inc"].sort(["followed_by_failure", "n_alerts"], descending=True)["app_id"].unique(maintain_order=True)
    with st.container(key="card-d2-agent-pick"):
        c1, c2 = st.columns([2, 1], vertical_alignment="bottom", gap="large")
        app = c1.selectbox("Application", apps.to_list(), format_func=short, key="ag_app")
        go_ = c2.button("Run the agents", icon=":material/play_arrow:", width="stretch", key="ag_run")
    if go_ or st.session_state.get("ag_last") == app:
        answer, bus = run_agents(f"Why did {app} fail?", Store.load(), save=False, use_llm=True)
        st.session_state["ag_last"] = app
    else:
        st.info("Pick an application and run the agents: the supervisor routes the question, the agents post "
                "findings, and low root-cause confidence sends the Correlator back for a wider window.")
        return
    with st.container(key="card-d2-agent-trace"):
        card_head("Agent trace", "Every message the agents posted, in order; rounds above 0 are retries")
        st.dataframe(pl.DataFrame([{"id": m.id, "round": m.round, "agent": m.sender, "kind": m.kind,
                                    "confidence": m.confidence, "message": m.summary[:300]} for m in bus.messages]),
                     hide_index=True, column_config={
                         "confidence": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f"),
                         "message": st.column_config.TextColumn(width="large")})
    with st.container(key="card-d2-agent-answer"):
        card_head("Advisor answer", "Built only from the trace above; ids in brackets point to its messages")
        st.markdown(answer)
    inc = d["inc"].filter(pl.col("app_id") == app).sort(["followed_by_failure", "n_alerts"], descending=True)
    c1, c2 = st.columns([1.1, 1], gap="medium")
    with c1, st.container(key="card-d2-agent-graph"):
        card_head("Evidence graph", "Alerts of the incident in time order, one row per container; red = first alert")
        g = _graph((C.out_dir() / "evidence_graph.json").stat().st_mtime if (C.out_dir() / "evidence_graph.json").exists() else 0)
        fig = _evidence_fig(g, inc["incident_id"][0]) if g is not None and inc.height else None
        show(fig) if fig is not None else st.info("No evidence graph for this application.")
    with c2, st.container(key="card-d2-agent-defects"):
        card_head("Defect suggestions", "Rule-based: dominant alert type of each container and the likely next failure")
        f = C.out_dir() / "defect_suggestions.csv"
        f = f if f.exists() else C.PROC / "defect_suggestions.csv"
        if f.exists():
            df = pl.read_csv(f).filter(pl.col("app_id") == app)
            st.dataframe(df.select("container_id", "alerts", "high", "dominant", "likely_next", "suggested_defect")
                         .with_columns(pl.col("container_id").str.slice(-9)), hide_index=True,
                         column_config={"suggested_defect": st.column_config.TextColumn(width="large")})
        else:
            st.info("Run the pipeline to create defect suggestions.")
