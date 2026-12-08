"""Correlation Agent: alerts -> enriched timeline -> incidents -> root cause.

  1. Enrich every alert with its service (the logging component), environment
     (host, role, cluster), dependency (HDFS, JVM memory, YARN, shuffle, driver
     RPC, Python worker) and the executors and hosts its failure lines *blame*:
     the driver names them ("Lost executor 5 on mesos-slave-08",
     "FetchFailed(BlockManagerId(5, mesos-slave-08, ...))").
  2. Incidents: alerts of one application attempt less than GAP_MIN apart.
  3. Lead-lag graph over alert types: edge A -> B when
     P(B within LAG_MIN after A) / P(B within LAG_MIN after any minute) >= MIN_LIFT,
     seen at least MIN_SUPPORT times. Clean apps count with their sample weight.
  4. Root cause per incident. Topology rules decide the scope (roadmap 5.1):
       errors that start from HDFS           -> storage / HDFS dependency
       >= 2 executors on one host, others ok  -> host (node) issue
       executors on several hosts at once     -> application / driver issue
       one executor                           -> executor-local issue
     The cause is the alert type ranked first by earliness, PageRank on the
     reversed lead-lag graph (types that come before many others) and severity.

`python -m logpulse.correlate` -> alerts_enriched.parquet, incidents.parquet,
leadlag_edges.parquet (in the dataset's output folder)
"""
from __future__ import annotations

import json
import math
import time
from datetime import datetime, timedelta, timezone

import networkx as nx
import polars as pl

from logpulse import config as C
from logpulse import signals as S
from logpulse.detect.rules import FAMILY_WEIGHT

KEYS = ["app_id", "container_id"]
GAP_MIN = 5  # a new incident starts after 5 alert-free minutes
LAG_MIN = 5  # lead-lag horizon: B follows A within 5 minutes
MIN_SUPPORT = 5  # an edge needs at least 5 weighted A -> B follow-ups
MIN_LIFT = 2.0  # ... and B twice as likely after A as after a random minute
HOST_SHARE = 0.8  # share of affected executors on one host for a host verdict
EARLY_TAU_MIN = 2.0  # earliness decays with this time constant
RC_WEIGHTS = {"early": 0.5, "causal": 0.3, "severity": 0.2}

HOST = r"[A-Za-z0-9][\w.-]*[A-Za-z0-9]"
# Who a failure line blames, in priority order: the executor/host that lost
# shuffle output or died, then the host a container failed on, then the host
# a failed task ran on.
BLAME_EXEC = [rf"BlockManagerId\((\d+), ({HOST}),", rf"Lost executor (\d+) on ({HOST})"]
BLAME_HOST = [rf"on host:? ({HOST})", rf"\(TID \d+, ({HOST})\)"]
# What an alert depends on, by its text; first match is the primary dependency.
DEPENDENCIES = {
    "HDFS": r"HadoopRDD|DFSClient|hdfs://|BlockMissingException|DataNode|NameNode",
    "JVM memory": r"OutOfMemoryError|memory limits|GC overhead|Java heap space|memoryOverhead",
    "YARN": r"YarnAllocator|ApplicationMaster|Container killed|Container marked as failed|container-launch",
    "shuffle": r"FetchFailed|RetryingBlockFetcher|BlockFetch|shuffle|remote fetches|Missing an output location",
    "driver RPC": (r"Failed to connect to driver|Heartbeat|disassociated|RpcEnv|TransportClient"
                   r"|TransportChannelHandler|Failed to send RPC|Error sending message|Connection refused"),
    "Python worker": r"PythonRunner|PythonWorkerFactory|pyspark|python",
}
FAMILY_DEPENDENCY = {
    "mem_kill": "JVM memory", "fetch_fail": "shuffle", "conn_err": "driver RPC",
    "driver_unreachable": "driver RPC", "container_exit": "YARN", "exec_lost": "YARN",
}
# Statistical alerts are named after the metric that deviated most.
METRIC_TYPE = {
    "n_bad": "error_spike", "err_rate": "error_spike", "n_exceptions": "exception_spike",
    "n_rare": "rare_template_spike", "task_s_p95": "slow_tasks", "bcast_ms_p95": "slow_broadcast",
    "fetch_ms_p95": "slow_shuffle_fetch", "py_ms_p95": "slow_python", "mem_used_pct": "memory_pressure",
}
TYPE_SEVERITY = {**FAMILY_WEIGHT, "silent_exit": 0.9, "memory_pressure": 0.5, "slow_tasks": 0.5,
                 "slow_shuffle_fetch": 0.5, "exception_spike": 0.5, "error_spike": 0.4,
                 "rare_template_spike": 0.4, "slow_broadcast": 0.4, "slow_python": 0.4,
                 "rare_sequence": 0.3, "unusual_mix": 0.3}
SCOPE_TEXT = {
    "dependency": "storage / HDFS dependency",
    "host": "host (node) issue",
    "application": "application / driver issue",
    "executors": "several executors, no single host",
    "executor": "executor-local issue (memory, skew, bad task)",
    "driver": "driver / application code: the app exited with an error and no executor or host problem came first",
}


def cluster_of(app_id: str) -> str:
    """YARN application ids embed the ResourceManager start time (ms). Apps that
    share it ran on the same cluster start-up (and Spark install)."""
    try:
        ms = int(app_id.split("_")[1])
        return "RM " + datetime.fromtimestamp(ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")
    except (IndexError, ValueError):
        return "unknown"


def with_families(alerts: pl.DataFrame, scores: pl.DataFrame) -> pl.DataFrame:
    """Every failure family present in the alert's window, heaviest first.
    `cause_family` skips `app_failed` when a more specific family shares the
    minute: "the app failed" is the outcome, the other family is the cause."""
    fams = sorted(FAMILY_WEIGHT, key=lambda k: -FAMILY_WEIGHT[k])
    present = (
        scores.select(*KEYS, "window", *[f"n_{k}" for k in fams])
        .with_columns(pl.concat_list([pl.when(pl.col(f"n_{k}") > 0).then(pl.lit(k)) for k in fams])
                      .list.drop_nulls().alias("families"))
        .select(*KEYS, "window", "families")
    )
    a = alerts.join(present, on=[*KEYS, "window"], how="left")
    specific = pl.col("families").list.set_difference(["app_failed"])
    return a.with_columns(
        pl.col("families").fill_null([]),
        pl.when(specific.list.len() > 0).then(pl.col("families").list.filter(pl.element() != "app_failed")
                                              .list.first())
        .otherwise(pl.col("rule_family")).alias("cause_family"),
    )


def alert_type() -> pl.Expr:
    first_metric = pl.col("stat_metrics").list.first().replace_strict(METRIC_TYPE, default="unusual_mix")
    return (
        pl.when(pl.col("cause_family").is_not_null()).then(pl.col("cause_family"))
        .when(pl.col("detectors_fired").list.contains("L5 silence")).then(pl.lit("silent_exit"))
        .when(pl.col("stat_metrics").list.len() > 0).then(first_metric)
        .when(pl.col("n_rare_trans") > 0).then(pl.lit("rare_sequence"))
        .otherwise(pl.lit("unusual_mix"))
        .alias("atype")
    )


def _dependency(text: pl.Expr) -> pl.Expr:
    out = pl.lit(None, pl.Utf8)
    for name, rx in reversed(DEPENDENCIES.items()):  # first rule wins
        out = pl.when(text.str.contains(rx)).then(pl.lit(name)).otherwise(out)
    return out


def failure_lines(alerts: pl.DataFrame) -> pl.DataFrame:
    """Failure-template lines (and crash traces) inside each alert window, with
    the executors and hosts they blame."""
    fail_ids = [t for ids in S.resolve(S.FAILURE_SIGNALS).values() for t in ids]
    keys = alerts.select(*KEYS, "window").unique()
    lines = (
        pl.scan_parquet(C.events_path())
        .filter(pl.col("template_id").is_in(fail_ids) | pl.col("stacktrace").str.contains("Exception in thread"))
        .with_columns(pl.col("ts").dt.truncate("1m").alias("window"))
        .join(keys.lazy(), on=[*KEYS, "window"], how="inner")
        .select(*KEYS, "window", "line_no", "component", "content")
        .collect()
    )
    ex = [pl.col("content").str.extract_groups(rx) for rx in BLAME_EXEC]
    hs = [pl.col("content").str.extract(rx, 1) for rx in BLAME_HOST]
    return lines.with_columns(
        pl.coalesce([e.struct.field("1") for e in ex]).alias("blamed_exec"),
        pl.coalesce([e.struct.field("2") for e in ex] + hs).alias("blamed_host"),
    )


def enrich(alerts: pl.DataFrame) -> pl.DataFrame:
    """One row per alert window, plus type, service, dependency, blame, cluster."""
    fl = failure_lines(alerts)
    blame = fl.sort("line_no").group_by(*KEYS, "window").agg(
        pl.col("blamed_exec").drop_nulls().unique(maintain_order=True).alias("blamed_execs"),
        pl.col("blamed_host").drop_nulls().unique(maintain_order=True).alias("blamed_hosts"),
        pl.col("component").first().alias("fail_component"),
        pl.col("content").str.slice(0, 300).str.join(" || ").alias("fail_text"),
    )
    ev0 = pl.col("evidence").list.first()
    a = (
        alerts.join(blame, on=[*KEYS, "window"], how="left")
        .with_columns(alert_type())
        .with_columns(
            pl.coalesce("fail_component", ev0.str.extract(r"^\S+ \S+ ([^:]+):", 1)).alias("service"),
            pl.when(pl.col("is_driver")).then(pl.lit("driver")).otherwise(pl.lit("executor")).alias("role"),
            pl.col("app_id").map_elements(cluster_of, return_dtype=pl.Utf8).alias("cluster"),
            # the one line that best shows the failure: a JVM crash's own trace line,
            # else the failure-template line, else the first evidence line
            pl.coalesce(
                pl.when(pl.col("atype") == "executor_crash")
                .then(pl.col("stacktrace").str.extract(r"(Exception in thread[^\n]*)", 1)),
                pl.col("fail_text").str.split(" || ").list.first(),
                ev0,
                pl.when(pl.col("atype") == "silent_exit")
                .then(pl.lit("(the executor's log ends here with no shutdown message)")),
            ).str.slice(0, 300).alias("key_line"),
            pl.concat_str(pl.col("fail_text").fill_null(""), pl.lit(" "),
                          pl.col("evidence").list.join(" ").fill_null(""), pl.lit(" "),
                          pl.col("stacktrace").fill_null("")).alias("_text"),
        )
        .with_columns(
            pl.coalesce(_dependency(pl.col("_text")),
                        pl.col("atype").replace_strict(FAMILY_DEPENDENCY, default=None)).alias("dependency"),
            pl.col("blamed_execs").fill_null([]),
            pl.col("blamed_hosts").fill_null([]),
        )
        .drop("_text", "fail_component")
    )
    return a


def incidents_of(a: pl.DataFrame) -> pl.DataFrame:
    """Assign incident ids: alerts of one attempt less than GAP_MIN apart."""
    gap = (pl.col("window").diff().dt.total_minutes() > GAP_MIN).fill_null(True)
    a = a.sort("app_id", "attempt", "window").with_columns(gap.over("app_id", "attempt").alias("_new"))
    a = a.with_columns(pl.col("_new").cum_sum().over("app_id", "attempt").alias("_k"))
    return a.with_columns(
        pl.format("{}-a{}-i{}", pl.col("app_id").str.replace("application_", ""), pl.col("attempt"),
                  pl.col("_k")).alias("incident_id")
    ).drop("_new", "_k")


# ------------------------------------------------------------------ lead-lag graph

def leadlag(a: pl.DataFrame, grid: pl.DataFrame, weights: dict[str, float]) -> pl.DataFrame:
    """Edges A -> B with P(B in (t, t+LAG] | A at t), base rate and lift.

    `grid`: (app_id, attempt, window) for every minute an attempt was alive.
    Occurrences are de-duplicated per (attempt, type, minute)."""
    w = pl.col("app_id").replace_strict(weights, default=1.0, return_dtype=pl.Float64)
    occ = a.select("app_id", "attempt", "atype", "window").unique()
    att = ["app_id", "attempt"]
    pairs = (
        occ.join(occ, on=att, suffix="_b")
        .filter((pl.col("atype") != pl.col("atype_b"))
                & (pl.col("window_b") > pl.col("window"))
                & (pl.col("window_b") <= pl.col("window") + timedelta(minutes=LAG_MIN)))
        .select(*att, "atype", "window", "atype_b").unique()
    )
    n_a = occ.with_columns(w.alias("w")).group_by("atype").agg(pl.col("w").sum().alias("n_a"),
                                                               pl.len().alias("count_a"))
    n_ab = pairs.with_columns(w.alias("w")).group_by("atype", "atype_b").agg(
        pl.col("w").sum().alias("n_ab"), pl.len().alias("count_ab"))
    # base rate: share of alive attempt-minutes followed by B within LAG
    flagged = (
        occ.with_columns(pl.int_ranges(1, LAG_MIN + 1).alias("k")).explode("k")
        .with_columns((pl.col("window") - pl.duration(minutes=pl.col("k"))).alias("window"))
        .select(*att, "window", pl.col("atype").alias("atype_b")).unique()
        .join(grid, on=[*att, "window"], how="inner")
    )
    total_w = grid.select(w.sum()).item()
    base = flagged.with_columns(w.alias("w")).group_by("atype_b").agg((pl.col("w").sum() / total_w).alias("base"))
    return (
        n_ab.join(n_a, on="atype").join(base, on="atype_b", how="left")
        .with_columns((pl.col("n_ab") / pl.col("n_a")).alias("p_b_given_a"))
        .with_columns((pl.col("p_b_given_a") / pl.col("base")).alias("lift"))
        .with_columns(((pl.col("n_ab") >= MIN_SUPPORT) & (pl.col("lift") >= MIN_LIFT)).alias("edge"))
        .rename({"atype": "a", "atype_b": "b"})
        .sort("lift", descending=True)
    )


def graph(edges: pl.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    for r in edges.filter("edge").iter_rows(named=True):
        g.add_edge(r["a"], r["b"], lift=r["lift"], p=r["p_b_given_a"], support=r["n_ab"])
    return g


def causal_rank(g: nx.DiGraph) -> dict[str, float]:
    """PageRank on the reversed graph: rank flows from effects to their
    precursors, so a type that comes before many others scores high.
    Normalised to [0, 1]; types outside the graph score 0."""
    if g.number_of_edges() == 0:
        return {}
    pr = nx.pagerank(g.reverse(copy=True), weight="lift")
    lo, hi = min(pr.values()), max(pr.values())
    return {k: (v - lo) / (hi - lo) if hi > lo else 1.0 for k, v in pr.items()}


# ------------------------------------------------------------------ root cause

def _exec_map(scores: pl.DataFrame) -> dict[tuple[str, int, str], tuple[str, str]]:
    """(app, attempt, executor_id) -> (container_id, host)."""
    m = scores.filter(~pl.col("is_driver")).select("app_id", "attempt", "executor_id", "container_id", "host").unique(
        subset=["app_id", "attempt", "executor_id"])
    return {(r[0], r[1], r[2]): (r[3], r[4]) for r in m.iter_rows()}


def root_cause(inc: pl.DataFrame, alive: list[tuple[str, str]], emap: dict, causal: dict[str, float]) -> dict:
    """inc: the alerts of one incident. alive: (container_id, host) of the
    executors alive during it. Returns the ranked causes and the verdict."""
    inc = inc.sort("window")
    t0 = inc["window"].min()
    app, attempt = inc["app_id"][0], inc["attempt"][0]

    # who is affected: executors that alerted, plus executors/hosts the driver blames
    affected: dict[str, str] = {}  # container -> host
    blamed_hosts: dict[str, int] = {}
    for r in inc.iter_rows(named=True):
        if not r["is_driver"]:
            affected[r["container_id"]] = r["host"] or "unknown host"
        for e in r["blamed_execs"]:
            hit = emap.get((app, attempt, e))
            if hit:
                affected[hit[0]] = hit[1] or "unknown host"
        for h in r["blamed_hosts"]:
            blamed_hosts[h] = blamed_hosts.get(h, 0) + 1
    per_host: dict[str, set[str]] = {}
    for c, h in affected.items():
        per_host.setdefault(h, set()).add(c)
    for h in blamed_hosts:  # a blamed host with no mapped container still counts once
        if h not in per_host:
            per_host[h] = {f"blamed@{h}"}
    n_aff = sum(len(v) for v in per_host.values())
    alive_hosts: dict[str, int] = {}
    for _, h in alive:
        h = h or "unknown host"
        alive_hosts[h] = alive_hosts.get(h, 0) + 1

    # rank candidate causes (alert types)
    cands = []
    for atype, g in inc.group_by("atype"):
        g = g.sort("window")
        first = g.row(0, named=True)
        dt = (first["window"] - t0).total_seconds() / 60
        early = math.exp(-dt / EARLY_TAU_MIN)
        sev = TYPE_SEVERITY.get(atype[0], 0.4)
        cz = causal.get(atype[0], 0.0)
        score = RC_WEIGHTS["early"] * early + RC_WEIGHTS["causal"] * cz + RC_WEIGHTS["severity"] * sev
        cands.append({"atype": atype[0], "score": round(score, 3), "first": first["window"],
                      "container_id": first["container_id"], "host": first["host"],
                      "is_driver": bool(first["is_driver"]), "service": first["service"],
                      "dependency": first["dependency"],
                      "evidence": first["key_line"],
                      "early": round(early, 2), "causal": round(cz, 2), "severity": sev})
    cands.sort(key=lambda c: (-c["score"], c["first"]))
    top = cands[0]

    # topology verdict
    first_deps = set(inc.filter(pl.col("window") == t0)["dependency"].drop_nulls())
    top_host, top_n = max(((h, len(v)) for h, v in per_host.items()), key=lambda x: x[1], default=(None, 0))
    others_alive = sum(n for h, n in alive_hosts.items() if h != top_host)
    others_hit = sum(len(v) for h, v in per_host.items() if h != top_host)
    if "HDFS" in first_deps:
        scope, target = "dependency", "HDFS"
        why = "the incident's first alert comes from HDFS input (HadoopRDD / DFSClient)"
    elif top_n >= 2 and top_n >= HOST_SHARE * n_aff and others_alive > others_hit:
        scope, target = "host", top_host
        ok = others_alive - others_hit
        why = (f"{top_n} affected executors are on {top_host} while "
               f"{ok} executor{'s' if ok != 1 else ''} on other hosts kept running")
    elif len(per_host) >= 2 and n_aff >= 2:
        scope, target = "application", app
        why = f"{n_aff} executors on {len(per_host)} hosts were hit in the same incident"
    elif n_aff == 1:
        (h, cs), = per_host.items()
        c = next(iter(cs))
        scope, target = "executor", c if not c.startswith("blamed@") else h
        why = f"one executor affected ({target} on {h}); the rest of the app was unaffected"
    elif top_n >= 2:
        scope, target = "executors", top_host
        why = f"{top_n} executors on {top_host}, but no healthy executors elsewhere to compare against"
    else:
        scope, target = "driver", top["container_id"]
        why = "only the driver alerted and no executor was named"
    return {
        "root_type": top["atype"], "root_container": top["container_id"], "root_host": top["host"],
        "root_service": top["service"], "root_dependency": top["dependency"], "root_evidence": top["evidence"],
        "scope": scope, "scope_text": SCOPE_TEXT[scope], "target": target, "why": why,
        "affected_executors": n_aff, "affected_hosts": sorted(per_host),
        "alive_executors": len(alive), "ranking": json.dumps(cands[:5], default=str),
    }


def build(alerts: pl.DataFrame, scores: pl.DataFrame, weights: dict[str, float]) -> tuple[pl.DataFrame, ...]:
    if "cause_family" not in alerts.columns:
        alerts = with_families(alerts, scores) if "n_mem_kill" in scores.columns else \
            alerts.with_columns(pl.col("rule_family").alias("cause_family"), pl.lit([]).alias("families"))
    a = incidents_of(enrich(alerts))
    grid = scores.select("app_id", "attempt", "window").unique()
    edges = leadlag(a, grid, weights)
    causal = causal_rank(graph(edges))
    a = a.with_columns(pl.col("atype").replace_strict(causal, default=0.0, return_dtype=pl.Float64).alias("causal"))

    emap = _exec_map(scores)
    execs = scores.filter(~pl.col("is_driver")).select("app_id", "attempt", "container_id", "host", "window")
    rows = []
    for (iid,), inc in a.group_by(["incident_id"], maintain_order=True):
        app, attempt = inc["app_id"][0], inc["attempt"][0]
        t0, t1 = inc["window"].min(), inc["window"].max()
        alive = execs.filter((pl.col("app_id") == app) & (pl.col("attempt") == attempt)
                             & pl.col("window").is_between(t0, t1)).select("container_id", "host").unique()
        rc = root_cause(inc, list(alive.iter_rows()), emap, causal)
        sev = inc["severity"].to_list()
        rows.append({
            "incident_id": iid, "app_id": app, "attempt": attempt, "start": t0, "end": t1,
            "first_alert_at": inc["alert_at"].min(), "n_alerts": inc.height,
            "n_containers": inc["container_id"].n_unique(), "n_hosts": inc["host"].n_unique(),
            "types": inc.sort("window")["atype"].unique(maintain_order=True).to_list(),
            "severity": "High" if "High" in sev else ("Medium" if "Medium" in sev else "Low"),
            "max_score": inc["score"].max(), "cluster": inc["cluster"][0], **rc,
        })
    incidents = pl.DataFrame(rows)

    # outcome: did the attempt fail after (or during) the incident?
    from logpulse.findings import failed_attempts
    fails = failed_attempts().select("app_id", "attempt", "fail_time")
    incidents = incidents.join(fails, on=["app_id", "attempt"], how="left").with_columns(
        (pl.col("fail_time").is_not_null() & (pl.col("fail_time") >= pl.col("start"))).alias("followed_by_failure"),
        ((pl.col("fail_time") - pl.col("first_alert_at")).dt.total_seconds() / 60).alias("lead_min"),
    ).sort("start")
    return a, incidents, edges


def main() -> None:
    t0 = time.time()
    out = C.out_dir()
    alerts = pl.read_parquet(out / "anomalies.parquet").filter(pl.col("is_anomaly"))
    scores = pl.read_parquet(out / "scores.parquet", columns=[
        "app_id", "container_id", "attempt", "window", "host", "executor_id", "is_driver",
        *[f"n_{k}" for k in FAMILY_WEIGHT]])
    manifest = pl.read_parquet(C.APPS_MANIFEST)
    weights = dict(zip(manifest["app_id"], manifest["weight"])) if C.dataset() == "filtered" else {}
    a, incidents, edges = build(alerts, scores, weights)
    a.write_parquet(out / "alerts_enriched.parquet")
    incidents.write_parquet(out / "incidents.parquet")
    edges.write_parquet(out / "leadlag_edges.parquet")

    print(f"[{C.dataset()}] {a.height:,} alerts -> {incidents.height} incidents in "
          f"{incidents['app_id'].n_unique()} apps | {time.time() - t0:.1f}s")
    print("lead-lag edges:", edges.filter('edge').height, "of", edges.height, "type pairs")
    print(edges.filter("edge").select("a", "b", pl.col("p_b_given_a").round(2), pl.col("lift").round(1),
                                      pl.col("count_ab")).head(12))
    print(incidents["scope"].value_counts().sort("count", descending=True))
    print(incidents["root_type"].value_counts().sort("count", descending=True).head(10))


if __name__ == "__main__":
    main()
