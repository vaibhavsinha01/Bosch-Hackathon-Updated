"""LogPulse dashboard: the system's eyes, in a dark admin layout.

`uv run streamlit run app/streamlit_app.py`

Reads whatever the pipeline last wrote (paths come from logpulse.config), so a
new pipeline run shows up on refresh. Pages: Dashboard, App explorer,
Normal vs real, Findings report. Filters in the toolbar apply to every page.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timedelta
from pathlib import Path

import plotly.graph_objects as go
import polars as pl
import streamlit as st
from plotly.subplots import make_subplots

ROOT = Path(__file__).resolve().parents[1]
os.chdir(ROOT)  # logpulse.config paths are relative to the project root
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from logpulse import config as C  # noqa: E402
from app import day2_pages as D2  # noqa: E402

ASSETS = ROOT / "app" / "assets"

# ---------------------------------------------------------------- design tokens (dark)
SURFACE, SURFACE_2, BORDER = "#20243a", "#252a44", "#2a2f4a"
INK, INK_2, INK_3, GRID = "#e6e8f2", "#a3a9c4", "#7d84a3", "#2c3150"
VIOLET, TEAL, BLUE = "#9887ef", "#00b894", "#338ced"  # categorical order, validated on #20243a
MUTED = "#4a5075"
STATUS = {"High": "#dc3c3d", "Medium": "#f18a59", "Low": "#fbb315"}  # critical / serious / warning
SEVERITIES = ["High", "Medium", "Low"]
SEQ = [[0.0, SURFACE], [0.12, "#1b3460"], [0.3, "#1757ac"], [0.5, "#2370cd"],
       [0.7, "#338ced"], [0.85, "#84b9f3"], [1.0, "#cce3fd"]]  # one hue, dark -> light
FONT = "Inter, -apple-system, 'Segoe UI', Helvetica, Arial, sans-serif"
NO_RULE = "no rule"
DAY_FMT = "%b %d '%y"
LIFECYCLE_RE = "disassociated! Shutting down|driver disconnected|RECEIVED SIGNAL"

CSS = f"""
<style>
:root {{ --surface:{SURFACE}; --surface2:{SURFACE_2}; --border:{BORDER}; --ink:{INK};
        --ink2:{INK_2}; --ink3:{INK_3}; --violet:{VIOLET}; }}
[data-testid="stHeader"] {{ background: transparent; }}
[data-testid="stDecoration"], [data-testid="stAppDeployButton"] {{ display: none; }}
[data-testid="stMainBlockContainer"] {{ padding: 2.2rem 2.2rem 3rem; max-width: 1580px; }}
div[class*="st-key-card"] {{
  background: var(--surface); border: 1px solid var(--border); border-radius: 12px;
  padding: 16px 18px 10px; box-shadow: 0 10px 28px rgba(4, 6, 16, .28);
}}
.page-head {{ display: flex; align-items: flex-end; justify-content: space-between; margin: 0 0 2px; }}
.page-title {{ font-size: 1.7rem; font-weight: 700; color: var(--ink); letter-spacing: -.01em; line-height: 1.2; }}
.crumbs {{ font-size: .82rem; color: var(--ink3); padding-bottom: 4px; }}
.crumbs .sep {{ margin: 0 .5rem; opacity: .6; }}
.crumbs .here {{ color: var(--ink); }}
.card-title {{ font-size: 1rem; font-weight: 650; color: var(--ink); }}
.card-sub {{ font-size: .78rem; color: var(--ink3); margin-top: 2px; }}
.kpi-value {{ font-size: 1.7rem; font-weight: 700; color: var(--ink); line-height: 1.15; white-space: nowrap; }}
.kpi-label {{ font-size: .82rem; color: var(--ink2); margin-top: 4px; display: flex; align-items: center; gap: 7px; }}
.kpi-sub {{ font-size: .74rem; color: var(--ink3); margin-top: 6px; }}
.dot {{ width: 8px; height: 8px; border-radius: 50%; display: inline-block; flex: none; }}
.stat-row {{ display: flex; gap: 34px; flex-wrap: wrap; margin: 2px 0 0; }}
.stat .v {{ font-size: 1.2rem; font-weight: 700; color: var(--ink); display: flex; align-items: center; gap: 8px; }}
.stat .l {{ font-size: .74rem; color: var(--ink3); }}
.kv {{ display: flex; justify-content: space-between; padding: 7px 2px; border-bottom: 1px dashed var(--border);
       font-size: .84rem; color: var(--ink2); }}
.kv b {{ color: var(--ink); font-weight: 650; }}
.big {{ font-size: 2.1rem; font-weight: 750; color: var(--ink); line-height: 1.1; }}
.big .unit {{ font-size: .95rem; font-weight: 500; color: var(--ink3); }}
.mini-label {{ font-size: .74rem; color: var(--ink3); margin: 10px 0 0; }}
.hero {{ font-size: 3rem; font-weight: 750; color: var(--ink); line-height: 1; }}
.prose {{ color: var(--ink2); font-size: .9rem; line-height: 1.55; }}
.prose code {{ color: var(--ink); }}
.side-profile {{ display: flex; align-items: center; gap: 12px; padding: 12px; margin: 2px 0 4px;
                 background: var(--surface2); border: 1px solid var(--border); border-radius: 12px; }}
.avatar {{ width: 40px; height: 40px; border-radius: 50%; flex: none; display: flex; align-items: center;
           justify-content: center; font-weight: 700; font-size: .85rem; color: #fff;
           background: linear-gradient(135deg, {VIOLET}, {BLUE}); box-shadow: 0 0 0 3px rgba(152, 135, 239, .18); }}
.p-name {{ font-weight: 650; color: var(--ink); font-size: .92rem; }}
.p-role {{ color: var(--ink3); font-size: .75rem; }}
.side-label {{ font-size: .68rem; letter-spacing: .12em; text-transform: uppercase; color: var(--ink3);
               font-weight: 650; margin: 14px 6px 2px; }}
.det-row {{ display: flex; justify-content: space-between; font-size: .8rem; color: var(--ink2); padding: 4px 8px; }}
.det-row b {{ color: var(--ink); font-weight: 600; }}
.side-foot {{ font-size: .72rem; color: var(--ink3); margin: 16px 6px 0; line-height: 1.45; }}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"] {{ padding: .42rem .6rem; border-radius: 8px; }}
[data-testid="stSidebar"] a[data-testid="stPageLink-NavLink"]::after {{
  content: "›"; margin-left: auto; padding-left: 8px; color: var(--ink3); font-size: 1.15rem; line-height: 1; }}
</style>
"""


# ---------------------------------------------------------------- helpers
def rgba(hex_: str, a: float) -> str:
    h = hex_.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{a})"


def human(x) -> str:
    x = float(x or 0)
    for unit, d in (("B", 1e9), ("M", 1e6), ("K", 1e3)):
        if abs(x) >= d:
            return f"{x / d:.1f}{unit}"
    return f"{x:,.0f}"


def pct(x) -> str:
    return "–" if x is None else f"{float(x):.0%}"


def mins(x) -> str:
    return "–" if x is None else f"{float(x):.1f} min"


def html(s: str) -> None:
    st.markdown(s, unsafe_allow_html=True)


def card_head(title: str, sub: str = "") -> None:
    html(f"<div class='card-title'>{title}</div>" + (f"<div class='card-sub'>{sub}</div>" if sub else ""))


def style(fig: go.Figure, height: int, legend: bool = False) -> go.Figure:
    fig.update_layout(
        template="plotly_dark", height=height, margin=dict(l=6, r=6, t=10, b=6), showlegend=legend,
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family=FONT, color=INK_2, size=12),
        hoverlabel=dict(bgcolor=SURFACE_2, bordercolor=BORDER, font=dict(family=FONT, color=INK, size=12)),
        legend=dict(orientation="h", x=0, y=1.02, xanchor="left", yanchor="bottom",
                    bgcolor="rgba(0,0,0,0)", font=dict(color=INK_2, size=12)),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_3, size=11))
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, linecolor=GRID, tickfont=dict(color=INK_3, size=11))
    return fig


def show(fig: go.Figure) -> None:
    st.plotly_chart(fig, theme=None, config={"displayModeBar": False}, width="stretch")


def spark(x, y, color: str, name: str, fmt: str = ",.0f", height: int = 64, markers: bool = False) -> None:
    """Single-series area sparkline with a fading fill and a hover tooltip."""
    y = [0 if v is None else v for v in y]
    fig = go.Figure(go.Scatter(
        x=x, y=y, name=name, mode="lines+markers" if markers else "lines",
        line=dict(color=color, width=2, shape="spline", smoothing=0.5),
        marker=dict(size=7, color=color, line=dict(color=SURFACE, width=2)),
        fill="tozeroy", fillgradient=dict(type="vertical", colorscale=[[0, rgba(color, 0)], [1, rgba(color, .42)]]),
        hovertemplate=f"%{{x}}<br>{name}: <b>%{{y:{fmt}}}</b><extra></extra>",
    ))
    style(fig, height)
    fig.update_layout(margin=dict(l=0, r=0, t=6, b=0), hovermode="x")
    fig.update_xaxes(visible=False, type="category")
    fig.update_yaxes(visible=False, range=[0, (max(y) if y else 0) * 1.18 or 1])
    show(fig)


def kpi(col, key: str, value: str, label: str, sub: str, x, y) -> None:
    with col.container(key=f"card-kpi-{key}"):
        a, b = st.columns([1.15, 1], vertical_alignment="center", gap="small")
        with a:
            html(f"<div class='kpi-value'>{value}</div>"
                 f"<div class='kpi-label'><span class='dot' style='background:{VIOLET}'></span>{label}</div>")
        with b:
            spark(x, y, VIOLET, label)
        html(f"<div class='kpi-sub'>{sub}</div>")


def day_labels(dates: pl.Series) -> list[str]:
    return dates.dt.strftime(DAY_FMT).to_list()


# ---------------------------------------------------------------- data
SCORE_COLS = ["app_id", "container_id", "window", "host", "is_driver", "n_events", "n_bad", "n_error", "n_warn",
              "task_s_p95", "mem_used_pct", "n_fetch_fail", "score", "is_anomaly", "severity"]


def stamp() -> tuple:
    out = C.out_dir()
    files = [out / "scores.parquet", out / "anomalies.parquet", out / "findings.json", C.report_path()]
    return tuple(f.stat().st_mtime if f.exists() else 0.0 for f in files)


@st.cache_data(show_spinner="Loading pipeline outputs…")
def load(stamp: tuple):
    out = C.out_dir()
    have = pl.read_parquet_schema(out / "scores.parquet")
    scores = pl.read_parquet(out / "scores.parquet", columns=[c for c in SCORE_COLS if c in have])
    for c in SCORE_COLS:
        if c not in scores.columns:
            scores = scores.with_columns(pl.lit(0).alias(c))
    scores = scores.with_columns(pl.col("is_driver").cast(pl.Boolean).fill_null(False))
    anoms = pl.read_parquet(out / "anomalies.parquet").with_columns(pl.col("is_driver").fill_null(False))
    tpl = C.PROC / "templates.parquet"
    templates = pl.read_parquet(tpl) if tpl.exists() else None
    fj = out / "findings.json"
    findings = json.loads(fj.read_text(encoding="utf-8")) if fj.exists() else {}
    rp = C.report_path()
    report = rp.read_text(encoding="utf-8") if rp.exists() else "_No findings report yet: run `python -m logpulse.orchestrator`._"
    return scores, anoms, templates, findings, report


@st.cache_data(show_spinner=False)
def raw_lines(container_id: str, start, end, limit: int = 12) -> pl.DataFrame:
    """The WARN/ERROR lines of one container-minute (what a naive alert would fire on)."""
    return (
        pl.scan_parquet(C.events_path())
        .filter((pl.col("container_id") == container_id) & (pl.col("ts") >= start) & (pl.col("ts") < end)
                & pl.col("level").is_in(["WARN", "ERROR"]))
        .select(pl.col("ts").dt.strftime("%H:%M:%S").alias("time"), "level", "component", "content")
        .head(limit).collect()
    )


def alerts_csv(al: pl.DataFrame) -> bytes:
    return al.sort("alert_at").select(
        "alert_at", "window", "app_id", "container_id", "host", "severity", pl.col("score").round(3),
        pl.col("rule_family").fill_null(""), pl.col("detectors_fired").list.join(" + ").alias("detectors"),
        pl.col("top_metrics").fill_null(""), pl.col("evidence").list.join(" | ").fill_null("").alias("evidence"),
    ).write_csv().encode()


# ---------------------------------------------------------------- shell
def last_runs() -> list[dict]:
    """Latest status per pipeline stage, from data/processed/run_log.json."""
    if not C.RUN_LOG.exists():
        return []
    latest: dict[str, dict] = {}
    for r in json.loads(C.RUN_LOG.read_text(encoding="utf-8")):
        latest[r["stage"]] = r
    return list(latest.values())


def sidebar(pages: list) -> None:
    st.logo(str(ASSETS / "logo.svg"), size="large")
    with st.sidebar:
        name = str(F.get("dataset_name", C.dataset())).title()
        html("<div class='side-profile'><div class='avatar'>LP</div><div>"
             "<div class='p-name'>Spark cluster</div>"
             f"<div class='p-role'>loghub · {name} run · {SCORES['app_id'].n_unique()} apps</div></div></div>")
        html("<div class='side-label'>Main menu</div>")
        for p in pages:
            st.page_link(p)
        dets = F.get("detectors") or []
        if dets:
            html("<div class='side-label'>Detectors · windows flagged</div>" + "".join(
                f"<div class='det-row'><span>{d.get('detector', '')}</span><b>{int(d.get('windows_hit', 0)):,}</b></div>"
                for d in dets))
        runs = last_runs()
        if runs:
            html("<div class='side-label'>Last pipeline run</div>" + "".join(
                f"<div class='det-row'><span>{r['stage']}</span><b>{str(r['status'])[:18]}</b></div>" for r in runs))
        when = datetime.fromtimestamp(max(STAMP))
        html(f"<div class='side-foot'>Pipeline output from {when:%d %b %Y, %H:%M}.<br>"
             "Every alert links back to its log lines.</div>")


def page_header(title: str) -> None:
    html("<div class='page-head'>"
         f"<div class='page-title'>{title}</div>"
         "<div class='crumbs'>LogPulse<span class='sep'>/</span>Spark · loghub"
         f"<span class='sep'>/</span><span class='here'>{title}</span></div></div>")


def toolbar() -> dict:
    dmin, dmax = SCORES["window"].min().date(), SCORES["window"].max().date()
    c1, c2, c3, c4, c5 = st.columns([2.2, 2.5, 1.7, 3.0, 1.1], vertical_alignment="center")
    rng = c1.date_input("Date range", value=(dmin, dmax), min_value=dmin, max_value=dmax,
                        format="YYYY-MM-DD", label_visibility="collapsed", key="f_dates")
    rng = list(rng) if isinstance(rng, (tuple, list)) else [rng]
    d0 = rng[0] if rng else dmin
    d1 = rng[1] if len(rng) > 1 else dmax
    sev = c2.segmented_control("Severity", ["All", *SEVERITIES], default="All",
                               label_visibility="collapsed", key="f_sev") or "All"
    fam_all = sorted(ANOMS.filter(pl.col("is_anomaly"))["rule_family"].fill_null(NO_RULE).unique().to_list())
    with c3.popover("Advanced options", icon=":material/tune:", width="stretch"):
        fams = st.multiselect("Failure families", fam_all, placeholder="All families", key="f_fams")
        role = st.radio("Containers", ["All", "Executors", "Drivers"], horizontal=True, key="f_role")
        min_score = st.slider("Minimum alert score", 0.0, 1.0, 0.0, 0.05, key="f_score")

    keep = pl.col("window").dt.date().is_between(d0, d1)
    if role != "All":
        keep = keep & (pl.col("is_driver") if role == "Drivers" else ~pl.col("is_driver"))
    s = SCORES.filter(keep)
    a_all = ANOMS.filter(keep)
    al = a_all.filter(pl.col("is_anomaly") & (pl.col("score") >= min_score))
    if sev != "All":
        al = al.filter(pl.col("severity") == sev)
    if fams:
        al = al.filter(pl.col("rule_family").fill_null(NO_RULE).is_in(fams))

    n_days = s["window"].dt.date().n_unique()
    c4.markdown(f"<div class='card-sub' style='text-align:right'>{d0:%d %b %Y} → {d1:%d %b %Y} · "
                f"{n_days} active days</div>",
                unsafe_allow_html=True)
    c5.download_button("Export", alerts_csv(al), file_name="logpulse_alerts.csv", mime="text/csv",
                       type="primary", icon=":material/download:", width="stretch",
                       help="Download the filtered alerts, with detectors and evidence, as CSV")
    return dict(scores=s, anoms=a_all, alerts=al)


# ---------------------------------------------------------------- pages
def dashboard() -> None:
    S, A = V["scores"], V["alerts"]
    if S.is_empty():
        st.info("No log windows in the selected range.")
        return
    day = pl.col("window").dt.date().alias("d")
    daily = (
        S.group_by(day).agg(pl.col("n_events").sum().alias("events"), pl.col("n_bad").sum().alias("bad"),
                            pl.col("n_fetch_fail").sum().alias("fetch"))
        .join(A.group_by(day).agg(pl.len().alias("alerts"), pl.col("app_id").n_unique().alias("apps")),
              on="d", how="left")
        .fill_null(0).sort("d")
    )
    x = day_labels(daily["d"])
    sevc = dict(A["severity"].value_counts().iter_rows()) if A.height else {}
    any_err = (pl.col("n_error") + pl.col("n_warn")) > 0
    err_min = S.filter(any_err).height
    life_share = S.filter(any_err & (pl.col("n_bad") == 0)).height / err_min if err_min else 0

    # KPI strip
    k = st.columns(4, gap="medium")
    kpi(k[0], "events", human(daily["events"].sum()), "Log events analysed",
        f"{daily.height} active days · {S['container_id'].n_unique():,} containers", x, daily["events"])
    kpi(k[1], "bad", f"{int(daily['bad'].sum()):,}", "Real WARN/ERROR",
        f"{life_share:.0%} of WARN/ERROR minutes were lifecycle noise", x, daily["bad"])
    kpi(k[2], "alerts", f"{A.height:,}", "Alert windows",
        " · ".join(f"{sevc.get(s, 0):,} {s}" for s in SEVERITIES), x, daily["alerts"])
    kpi(k[3], "apps", f"{A['app_id'].n_unique()} / {S['app_id'].n_unique()}", "Apps with alerts",
        f"{A['container_id'].n_unique():,} containers on {A['host'].n_unique()} hosts", x, daily["apps"])

    # activity overview + failure-family radar
    left, right = st.columns([2.15, 1], gap="medium")
    with left, st.container(key="card-activity"):
        h1, h2 = st.columns([3, 1.5], vertical_alignment="center")
        with h1:
            card_head("Alert activity overview", "Alert windows per period, stacked by severity")
        with h2.container(horizontal=True, horizontal_alignment="right"):
            gran = st.segmented_control("Period", ["Day", "Week", "Month"], default="Day",
                                        key="gran", label_visibility="collapsed") or "Day"
        every = {"Day": "1d", "Week": "1w", "Month": "1mo"}[gran]
        tick = {"Day": DAY_FMT, "Week": DAY_FMT, "Month": "%b %Y"}[gran]
        p = pl.col("window").dt.truncate(every).alias("p")
        tab = S.select(p).unique()
        cnt = A.group_by(p, "severity").agg(pl.len().alias("n"))
        for s in SEVERITIES:
            tab = tab.join(cnt.filter(pl.col("severity") == s).select("p", pl.col("n").alias(s)), on="p", how="left")
        tab = tab.fill_null(0).sort("p").with_columns(pl.sum_horizontal(SEVERITIES).alias("total"))
        xs = tab["p"].dt.strftime(tick).to_list()
        unit = gran.lower()
        peak = tab.row(int(tab["total"].arg_max()), named=True) if tab.height else None
        stats = [(f"{A.height:,}", "alert windows")] + [
            (f"<span class='dot' style='background:{STATUS[s]}'></span>{sevc.get(s, 0):,}", s) for s in SEVERITIES]
        if peak and peak["total"]:
            stats.append((f"{peak['total']:,}", f"busiest {unit} · {peak['p']:{tick}}"))
        html("<div class='stat-row'>" + "".join(
            f"<div class='stat'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for v, l in stats) + "</div>")
        fig = go.Figure()
        for s in SEVERITIES:  # High at the bottom of the stack
            fig.add_trace(go.Scatter(
                x=xs, y=tab[s], name=s, stackgroup="sev", mode="lines",
                line=dict(color=STATUS[s], width=2, shape="spline", smoothing=0.35),
                fillcolor=rgba(STATUS[s], 0.30), hovertemplate=f"{s}: %{{y:,}}<extra></extra>",
            ))
        style(fig, 318, legend=True)
        fig.update_layout(hovermode="x unified", margin=dict(l=6, r=6, t=34, b=6),
                          legend=dict(x=1, xanchor="right", y=1.0, yanchor="bottom", traceorder="normal"))
        step = max(1, -(-len(xs) // 9))  # at most ~9 labels so they never collide
        fig.update_xaxes(type="category", tickangle=0, tickmode="array", tickvals=xs[::step], showspikes=True, spikecolor=INK_3, spikethickness=1,
                         spikedash="dot", spikemode="across")
        fig.update_yaxes(title=dict(text=f"alert windows per {unit}", font=dict(color=INK_3, size=11)))
        show(fig)
        st.caption(f"{tab.height} {unit}s with Spark activity in range; {unit}s with no activity are skipped.")

    with right, st.container(key="card-radar"):
        card_head("Failure family profile", "How alerts spread across failure families")
        fam = (A.group_by(pl.col("rule_family").fill_null(NO_RULE).alias("f"))
               .agg(pl.len().alias("w"), pl.col("app_id").n_unique().alias("a"))
               .sort("w", descending=True).head(8))
        if fam.height < 3:
            st.caption("A profile needs at least three failure families in the selection.")
        else:
            theta = [f.replace("_", " ") for f in fam["f"]]
            n_apps = max(A["app_id"].n_unique(), 1)
            series = [("% of alert windows", (fam["w"] / A.height * 100).to_list(), fam["w"].to_list(), VIOLET, "windows"),
                      ("% of alerted apps", (fam["a"] / n_apps * 100).to_list(), fam["a"].to_list(), TEAL, "apps")]
            fig = go.Figure()
            for name, r, n, color, what in series:
                fig.add_trace(go.Scatterpolar(
                    r=r + r[:1], theta=theta + theta[:1], customdata=n + n[:1], name=name, mode="lines+markers",
                    fill="toself", fillcolor=rgba(color, .22), line=dict(color=color, width=2),
                    marker=dict(size=6, color=color, line=dict(color=SURFACE, width=1.5)),
                    hovertemplate=f"<b>%{{theta}}</b><br>{name}: %{{r:.0f}}% (%{{customdata:,}} {what})<extra></extra>",
                ))
            style(fig, 392, legend=True)
            fig.update_layout(
                margin=dict(l=44, r=44, t=18, b=10),
                legend=dict(x=0.5, xanchor="center", y=-0.1, yanchor="top"),
                polar=dict(bgcolor="rgba(0,0,0,0)",
                           radialaxis=dict(gridcolor=GRID, linecolor=GRID, showline=False, ticksuffix="%", angle=90,
                                           nticks=4, tickfont=dict(color=INK_3, size=9), tickangle=0),
                           angularaxis=dict(gridcolor=GRID, linecolor=GRID, tickfont=dict(color=INK_2, size=11))),
            )
            show(fig)

    # bottom row: task latency, fetch failures, early warning
    b1, b2, b3 = st.columns([1, 1, 2], gap="medium")
    with b1, st.container(key="card-task"):
        card_head("Task duration p95", "Median of per-minute p95, per active day")
        t = S.filter(pl.col("task_s_p95").is_not_null())
        if t.is_empty():
            st.caption("No finished tasks in the selection.")
        else:
            td = t.group_by(day).agg(pl.col("task_s_p95").median().alias("v")).sort("d")
            html(f"<div class='big'>{t['task_s_p95'].median():.1f}<span class='unit'> s</span></div>"
                 f"<div class='kpi-sub'>worst minute {t['task_s_p95'].max():,.0f} s · {t.height:,} minutes with tasks</div>")
            spark(day_labels(td["d"]), td["v"].to_list(), VIOLET, "median p95 (s)", ",.1f", height=262)
    with b2, st.container(key="card-fetch"):
        card_head("Shuffle fetch failures", "FetchFailed lines per active day")
        n_fetch = int(daily["fetch"].sum())
        hit = S.filter(pl.col("n_fetch_fail") > 0)
        html(f"<div class='big'>{n_fetch:,}</div>"
             f"<div class='kpi-sub'>in {hit['app_id'].n_unique()} apps · {hit.height:,} minutes</div>")
        spark(x, daily["fetch"].to_list(), TEAL, "fetch failures", ",.0f", height=262, markers=True)
    with b3, st.container(key="card-ew"):
        card_head("Early warning & validation", "Whole run · ground truth = apps YARN had to retry")
        ew, val = F.get("early_warning") or {}, F.get("validation") or {}
        l, r = st.columns([1.2, 1], gap="large")
        with l:
            rows = [("Precision (app level)", pct(val.get("precision"))), ("Recall", pct(val.get("recall"))),
                    ("False alarm rate", pct(val.get("false_alarm_rate"))),
                    ("Median lead time", mins(ew.get("median_lead_min"))),
                    ("p75 lead time", mins(ew.get("p75_lead_min")))]
            html("".join(f"<div class='kv'><span>{a}</span><b>{b}</b></div>" for a, b in rows))
            dets = F.get("detectors") or []
            if dets:
                html("<div class='mini-label'>Windows each detector flagged</div>")
                names = [d.get("detector", "").split(" ")[0] for d in dets]
                hits = [int(d.get("windows_hit", 0)) for d in dets]
                fig = go.Figure(go.Bar(
                    x=names, y=hits, marker=dict(color=VIOLET, cornerradius=4), width=0.45,
                    text=[human(h) for h in hits], textposition="outside", textfont=dict(color=INK_2, size=11),
                    customdata=[d.get("detector", "") for d in dets],
                    hovertemplate="%{customdata}: %{y:,} windows<extra></extra>", cliponaxis=False,
                ))
                style(fig, 132)
                fig.update_layout(margin=dict(l=0, r=0, t=16, b=0))
                fig.update_yaxes(visible=False)
                show(fig)
        with r:
            warned, failed = ew.get("warned_before_failure"), ew.get("failed_attempts")
            html(f"<div class='big'>{warned if warned is not None else '–'}<span class='unit'> / "
                 f"{failed if failed is not None else '–'}</span></div>"
                 "<div class='kpi-sub'>failed attempts flagged before the failure</div>")
            vals = [sevc.get(s, 0) for s in SEVERITIES]
            fig = go.Figure(go.Pie(
                labels=SEVERITIES, values=vals, hole=.72, sort=False, direction="clockwise",
                marker=dict(colors=[STATUS[s] for s in SEVERITIES], line=dict(color=SURFACE, width=2)),
                textinfo="none", hovertemplate="%{label}: %{value:,} alert windows (%{percent})<extra></extra>",
            ))
            style(fig, 206, legend=True)
            fig.update_layout(
                margin=dict(l=0, r=0, t=8, b=0), legend=dict(x=1.0, xanchor="left", y=0.5, yanchor="middle",
                                                             orientation="v"),
                annotations=[dict(text=f"<b>{sum(vals):,}</b><br><span style='font-size:11px;color:{INK_3}'>alerts</span>",
                                  x=0.5, y=0.5, showarrow=False, font=dict(size=17, color=INK))],
            )
            show(fig)

    # latest alerts + hosts
    t1, t2 = st.columns([2.3, 1], gap="medium")
    with t1, st.container(key="card-recent"):
        card_head("Latest alerts", "Most recent alert windows in the selection, with the first evidence line")
        tbl = A.sort("alert_at", descending=True).head(250).select(
            pl.col("alert_at").dt.strftime("%Y-%m-%d %H:%M").alias("raised"),
            pl.col("app_id").str.replace("application_", "").alias("app"),
            pl.concat_str(pl.lit("…"), pl.col("container_id").str.slice(-9)).alias("container"),
            pl.col("host").fill_null("—"), "severity", "score",
            pl.col("rule_family").fill_null("—").str.replace_all("_", " ").alias("family"),
            pl.col("detectors_fired").list.join(" + ").alias("detectors"),
            pl.col("evidence").list.first().fill_null("").alias("evidence"),
        )
        st.dataframe(tbl, hide_index=True, height=372, width="stretch", column_config={
            "raised": st.column_config.TextColumn("Raised at"),
            "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f", width="small"),
            "evidence": st.column_config.TextColumn("First evidence line", width="large"),
        })
    with t2, st.container(key="card-hosts"):
        card_head("Hosts under pressure", "Alert windows per host, top 8")
        hosts = (A.group_by(pl.col("host").fill_null("unmapped IP"))
                 .agg(pl.len().alias("n"), (pl.col("severity") == "High").sum().alias("high"),
                      pl.col("app_id").n_unique().alias("apps"))
                 .sort("n", descending=True).head(8).sort("n"))
        if hosts.is_empty():
            st.caption("No alerts in the selection.")
        else:
            fig = go.Figure(go.Bar(
                x=hosts["n"], y=hosts["host"], orientation="h", marker=dict(color=VIOLET, cornerradius=4), width=0.5,
                text=hosts["n"], textposition="outside", textfont=dict(color=INK_2, size=11), cliponaxis=False,
                customdata=hosts.select("high", "apps").to_numpy(),
                hovertemplate="<b>%{y}</b><br>%{x:,} alert windows · %{customdata[0]:,} High · "
                              "%{customdata[1]} apps<extra></extra>",
            ))
            style(fig, 352)
            fig.update_layout(margin=dict(l=0, r=28, t=6, b=0))
            fig.update_xaxes(visible=False)
            fig.update_yaxes(showgrid=False, tickfont=dict(color=INK_2, size=11))
            show(fig)


def app_explorer() -> None:
    S, A = V["scores"], V["alerts"]
    if A.is_empty():
        st.info("No alerts match the current filters.")
        return
    per_app = (A.group_by("app_id").agg(pl.len().alias("n"), (pl.col("severity") == "High").sum().alias("high"))
               .sort(["high", "n"], descending=True))
    labels = {r["app_id"]: f"{r['app_id']}  ·  {r['n']} alerts ({r['high']} High)" for r in per_app.iter_rows(named=True)}

    with st.container(key="card-app-pick"):
        c1, c2 = st.columns([1.25, 2], vertical_alignment="center", gap="large")
        app = c1.selectbox("Application", per_app["app_id"].to_list(), format_func=labels.get, key="app_pick")
        s_app = S.filter(pl.col("app_id") == app)
        a_app = A.filter(pl.col("app_id") == app)
        first = a_app["alert_at"].min()
        attempts = a_app["attempt"].max() if "attempt" in a_app.columns else None
        stats = [(f"{s_app['container_id'].n_unique():,}", "containers"), (f"{s_app['host'].n_unique()}", "hosts"),
                 (f"{a_app.height:,}", "alert windows"),
                 (f"<span class='dot' style='background:{STATUS['High']}'></span>"
                  f"{(a_app['severity'] == 'High').sum():,}", "High"),
                 (f"{first:%m-%d %H:%M}" if first else "–", "first alert raised"),
                 (f"{attempts}" if attempts is not None else "–", "YARN attempt")]
        with c2:
            html("<div class='stat-row' style='justify-content:flex-end'>" + "".join(
                f"<div class='stat'><div class='v'>{v}</div><div class='l'>{l}</div></div>" for v, l in stats) + "</div>")

    order = (s_app.group_by("container_id").agg(pl.col("window").min().alias("w0"))
             .sort("w0")["container_id"].to_list())
    with st.container(key="card-heat"):
        card_head("Anomaly score per container per minute",
                  f"{len(order)} containers · brighter cells are more anomalous; empty cells mean no log lines")
        short = {cid: "…" + cid[-9:] for cid in order}
        piv = s_app.select("container_id", "window", "score").pivot(
            on="window", index="container_id", values="score", aggregate_function="max")
        piv = piv.join(pl.DataFrame({"container_id": order, "_o": list(range(len(order)))}),
                       on="container_id").sort("_o")
        cols = sorted(c for c in piv.columns if c not in ("container_id", "_o"))
        fig = go.Figure(go.Heatmap(
            z=piv.select(cols).to_numpy(), x=cols, y=[short[c] for c in piv["container_id"]],
            colorscale=SEQ, zmin=0, zmax=1, xgap=1, ygap=1, hoverongaps=False,
            colorbar=dict(title=dict(text="score", font=dict(color=INK_2, size=11)), thickness=10,
                          outlinewidth=0, tickfont=dict(color=INK_3, size=10)),
            hovertemplate="container %{y}<br>%{x}<br>score %{z:.2f}<extra></extra>",
        ))
        style(fig, min(120 + 16 * len(order), 620))
        fig.update_yaxes(showgrid=False, tickfont=dict(color=INK_2, size=10))
        show(fig)

    top_c = a_app.sort("score", descending=True)["container_id"].to_list()
    default = top_c[0] if top_c and top_c[0] in order else order[0]
    with st.container(key="card-timeline"):
        h1, h2 = st.columns([1.4, 1], vertical_alignment="center")
        with h1:
            card_head("Container timeline", "Four signals per minute; shaded minutes raised an alert")
        host_of = dict(s_app.select("container_id", "host").unique("container_id").iter_rows())
        cont = h2.selectbox("Container", order, index=order.index(default), label_visibility="collapsed",
                            format_func=lambda c: f"{c}  ·  {host_of.get(c) or 'unknown host'}", key="cont_pick")
        s_c = s_app.filter(pl.col("container_id") == cont).sort("window")
        a_c = a_app.filter(pl.col("container_id") == cont)
        panels = [("n_events", "Events / min"), ("n_bad", "Real WARN/ERROR / min"),
                  ("task_s_p95", "Task duration p95 (s)"), ("mem_used_pct", "Storage memory used (% of capacity)")]
        fig = make_subplots(rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.07,
                            subplot_titles=[p[1] for p in panels])
        for i, (col, name) in enumerate(panels, start=1):
            y = s_c[col] * (100 if col == "mem_used_pct" else 1)
            fig.add_trace(go.Scatter(x=s_c["window"], y=y, mode="lines", line=dict(color=VIOLET, width=2),
                                     connectgaps=col == "mem_used_pct", name=name, showlegend=False,
                                     hovertemplate=f"{name}: %{{y:.3g}}<extra></extra>"), row=i, col=1)
        for sev in SEVERITIES:
            pts = a_c.filter(pl.col("severity") == sev)
            if pts.height:
                fig.add_trace(go.Scatter(
                    x=pts["window"], y=pts["n_events"], mode="markers", name=f"{sev} alert",
                    marker=dict(color=STATUS[sev], size=11, line=dict(color=SURFACE, width=2)),
                    customdata=pts.select(pl.col("rule_family").fill_null(pl.col("detectors_fired").list.join("+")),
                                          pl.col("top_metrics").fill_null("")).to_numpy(),
                    hovertemplate=f"<b>{sev} alert</b><br>%{{customdata[0]}}<br>%{{customdata[1]}}<extra></extra>",
                ), row=1, col=1)
        for w, sev in a_c.select("window", "severity").iter_rows():
            fig.add_vrect(x0=w, x1=w + timedelta(minutes=1), fillcolor=STATUS[sev], opacity=0.16, line_width=0)
        style(fig, 640, legend=True)
        fig.update_yaxes(tickformat=".2~f", ticksuffix="%", row=4, col=1)
        fig.update_yaxes(tickformat="~s", row=1, col=1)
        fig.update_layout(hovermode="x unified", margin=dict(l=6, r=6, t=48, b=6),
                          legend=dict(x=1, xanchor="right", y=1.06, yanchor="bottom"))
        fig.update_annotations(font=dict(size=12, color=INK_2), x=0, xanchor="left")
        show(fig)

    with st.container(key="card-app-alerts"):
        card_head(f"Alerts in this app ({a_app.height})", "Every alert with its detectors, top metrics and evidence")
        table = a_app.sort("window").select(
            pl.col("window").dt.strftime("%m-%d %H:%M").alias("minute"), "container_id", pl.col("host").fill_null("—"), "severity",
            "score", pl.col("detectors_fired").list.join(" + ").alias("detectors"),
            pl.col("rule_family").fill_null("—").alias("family"),
            "top_metrics", pl.col("evidence").list.join("\n").alias("evidence"),
        )
        st.dataframe(table, hide_index=True, width="stretch", height=320, column_config={
            "score": st.column_config.ProgressColumn("Score", min_value=0.0, max_value=1.0, format="%.2f", width="small"),
            "evidence": st.column_config.TextColumn("Evidence", width="large"),
        })
        if a_c.height:
            html("<div class='mini-label'>Stack trace from the top alert in the selected container</div>")
            trace = a_c.sort("score", descending=True)["stacktrace"].drop_nulls()
            st.code(trace[0] if trace.len() else "(no stack trace in this window)", language="text")


def normal_vs_real() -> None:
    S, AN, A = V["scores"], V["anoms"], V["alerts"]
    any_err = (pl.col("n_error") + pl.col("n_warn")) > 0
    err_w = S.filter(any_err).height
    bad_w = S.filter(pl.col("n_bad") > 0).height
    life_w = S.filter(any_err & (pl.col("n_bad") == 0)).height
    share = life_w / err_w if err_w else 0

    top_l, top_r = st.columns([1, 1.7], gap="medium")
    with top_l, st.container(key="card-hero"):
        html(f"<div class='hero'>{share:.0%}</div>"
             "<div class='card-title' style='margin-top:8px'>of minutes with WARN/ERROR are normal</div>"
             "<div class='prose' style='margin-top:10px'>Spark 1.x executors log <code>Driver … disassociated! "
             "Shutting down</code> (ERROR) and <code>driver disconnected</code> (WARN) every time an application "
             "ends normally. Counting raw errors would flag almost every app, so LogPulse labels these templates "
             "as lifecycle and alerts only on the rest.</div>")
    with top_r, st.container(key="card-compare"):
        card_head("Minutes a naive error count would flag", "Container-minutes in the selection")
        fig = go.Figure(go.Bar(
            x=[err_w, bad_w], y=["Any WARN/ERROR", "After removing lifecycle"], orientation="h",
            marker=dict(color=[MUTED, VIOLET], cornerradius=4), width=0.5,
            text=[f"{err_w:,}", f"{bad_w:,}"], textposition="outside", textfont=dict(color=INK_2), cliponaxis=False,
            hovertemplate="%{y}: %{x:,} minutes<extra></extra>",
        ))
        style(fig, 150)
        fig.update_layout(margin=dict(l=0, r=48, t=6, b=0))
        fig.update_xaxes(visible=False)
        fig.update_yaxes(showgrid=False, autorange="reversed", tickfont=dict(color=INK_2, size=12))
        show(fig)
        reasons = (AN.filter(~pl.col("is_anomaly") & pl.col("normal_reason").is_not_null())
                   .group_by("normal_reason").agg(pl.len().alias("n")).sort("n", descending=True))
        if reasons.height:
            html("<div class='mini-label'>Windows the detectors saw but did not alert on</div>" + "".join(
                f"<div class='kv'><span>{r['normal_reason']}</span><b>{r['n']:,}</b></div>"
                for r in reasons.iter_rows(named=True)))

    l, r = st.columns(2, gap="medium")
    sup = AN.filter(pl.col("normal_reason").fill_null("").str.starts_with("normal: lifecycle")).sort("window")
    real = A.filter(pl.col("severity") == "High").sort("score", descending=True)
    if real.is_empty():
        real = A.sort("score", descending=True)
    with l, st.container(key="card-suppressed"):
        if sup.height:
            row = sup.row(sup.height // 2, named=True)
            card_head("Suppressed: normal shutdown",
                      f"{row['container_id']} · {row['window']:%Y-%m-%d %H:%M} · {row['normal_reason']}")
            st.dataframe(raw_lines(row["container_id"], row["window"], row["window"] + timedelta(minutes=1)),
                         hide_index=True, width="stretch")
        else:
            card_head("Suppressed: normal shutdown", "No suppressed lifecycle windows in the selection")
    with r, st.container(key="card-real"):
        if real.height:
            row = real.row(0, named=True)
            card_head(f"Alerted: real failure ({row['severity']})",
                      f"{row['container_id']} · {row['window']:%Y-%m-%d %H:%M} · "
                      f"{row['rule_family'] or 'no rule'} · score {row['score']:.2f}")
            st.dataframe(pl.DataFrame({"evidence": row["evidence"] or []}), hide_index=True, width="stretch")
        else:
            card_head("Alerted: real failure", "No alerts in the selection")

    if TEMPLATES is not None:
        with st.container(key="card-templates"):
            card_head("Top real WARN/ERROR templates", "Whole run · lifecycle messages removed")
            top_bad = (TEMPLATES.filter(pl.col("severity") != "INFO")
                       .filter(~pl.col("template").str.contains(LIFECYCLE_RE))
                       .sort("n", descending=True).head(12)
                       .select("template_id", "severity", pl.col("n").alias("events"), pl.col("n_apps").alias("apps"),
                               "template"))
            st.dataframe(top_bad, hide_index=True, width="stretch", column_config={
                "template": st.column_config.TextColumn("Template", width="large")})


def findings_report() -> None:
    D2.reports(REPORT)


# ---------------------------------------------------------------- run
st.set_page_config(page_title="LogPulse", page_icon=":material/monitor_heart:", layout="wide",
                   initial_sidebar_state="expanded")
st.html(CSS)
STAMP = stamp()
SCORES, ANOMS, TEMPLATES, F, REPORT = load(STAMP)
D2.bind(globals())

PAGES = [
    st.Page(dashboard, title="Dashboard", icon=":material/space_dashboard:", default=True),
    st.Page(D2.risk_actions, title="Risk & actions", icon=":material/warning:"),
    st.Page(D2.replay, title="Replay", icon=":material/replay:"),
    st.Page(D2.root_cause, title="Root cause", icon=":material/hub:"),
    st.Page(D2.agent_workflow, title="Agent workflow", icon=":material/smart_toy:"),
    st.Page(D2.advisor_chat, title="Advisor", icon=":material/forum:"),
    st.Page(app_explorer, title="App explorer", icon=":material/account_tree:"),
    st.Page(normal_vs_real, title="Normal vs real", icon=":material/rule:"),
    st.Page(findings_report, title="Findings report", icon=":material/description:"),
]
DAY1_FILTERED = {"Dashboard", "App explorer", "Normal vs real"}  # pages that use the date/severity toolbar
pg = st.navigation(PAGES, position="hidden")
sidebar(PAGES)
page_header(pg.title)
V = toolbar() if pg.title in DAY1_FILTERED else {}
pg.run()
