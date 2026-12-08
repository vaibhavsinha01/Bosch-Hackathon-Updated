"""Evidence graph: one networkx graph linking incidents, alerts, containers, hosts and apps.

Node kinds: incident, alert, container, host, app.
Edges:      alert -part_of-> incident, incident -in_app-> app, incident -blames-> host|container,
            alert -on-> container, container -runs_on-> host, alert -precedes-> next alert of the same incident.

`explain(g, incident_id)` answers "why this root cause?": the blamed node and the alerts that support it, in time order.
`python -m logpulse.evidence_graph` -> data/processed/evidence_graph.json
"""
from __future__ import annotations

import json

import networkx as nx
import polars as pl

from logpulse import config as C


def build(alerts: pl.DataFrame, incidents: pl.DataFrame) -> nx.DiGraph:
    g = nx.DiGraph()
    for r in incidents.iter_rows(named=True):
        inc = f"inc:{r['incident_id']}"
        g.add_node(inc, kind="incident", app=r["app_id"], scope=r["scope"], target=r["target"], why=r["why"],
                   root_type=r["root_type"], start=str(r["start"]), followed_by_failure=r["followed_by_failure"])
        g.add_node(f"app:{r['app_id']}", kind="app")
        g.add_edge(inc, f"app:{r['app_id']}", rel="in_app")
        if r["root_host"]:
            g.add_node(f"host:{r['root_host']}", kind="host")
            g.add_edge(inc, f"host:{r['root_host']}", rel="blames" if r["scope"] == "host" else "touches")
        if r["root_container"]:
            g.add_node(f"ctr:{r['root_container']}", kind="container")
            g.add_edge(inc, f"ctr:{r['root_container']}", rel="blames" if r["scope"] == "executor" else "root_in")

    alerts = alerts.filter(pl.col("incident_id").is_not_null()).sort(["incident_id", "alert_at"])
    prev_of: dict[str, str] = {}
    for r in alerts.iter_rows(named=True):
        inc = f"inc:{r['incident_id']}"
        if inc not in g:
            continue
        node = f"alert:{r['container_id']}:{r['window'].isoformat()}"
        ev = r["evidence"][0] if r["evidence"] else r["key_line"]
        g.add_node(node, kind="alert", atype=r["atype"], severity=r["severity"], score=r["score"],
                   alert_at=str(r["alert_at"]), evidence=ev)
        g.add_edge(node, inc, rel="part_of")
        ctr = f"ctr:{r['container_id']}"
        g.add_node(ctr, kind="container", host=r["host"])
        g.add_edge(node, ctr, rel="on")
        if r["host"]:
            g.add_node(f"host:{r['host']}", kind="host")
            g.add_edge(ctr, f"host:{r['host']}", rel="runs_on")
        if inc in prev_of:
            g.add_edge(prev_of[inc], node, rel="precedes")
        prev_of[inc] = node
    return g


def explain(g: nx.DiGraph, incident_id: str) -> dict:
    inc = f"inc:{incident_id}"
    if inc not in g:
        raise KeyError(incident_id)
    blamed = [v for _, v, d in g.out_edges(inc, data=True) if d["rel"] == "blames"]
    alerts = sorted((u for u, _, d in g.in_edges(inc, data=True) if d["rel"] == "part_of"),
                    key=lambda n: g.nodes[n]["alert_at"])
    return {
        "incident": incident_id,
        "scope": g.nodes[inc]["scope"],
        "why": g.nodes[inc]["why"],
        "blamed": blamed,
        "trigger": alerts[0] if alerts else None,
        "alerts": [{"node": a, "atype": g.nodes[a]["atype"], "at": g.nodes[a]["alert_at"],
                    "container": next((v for _, v, d in g.out_edges(a, data=True) if d["rel"] == "on"), None),
                    "evidence": g.nodes[a]["evidence"]} for a in alerts],
    }


def save(g: nx.DiGraph, path=None) -> None:
    path = path or C.out_dir() / "evidence_graph.json"
    path.write_text(json.dumps(nx.node_link_data(g, edges="edges"), default=str), encoding="utf-8")


def main() -> None:
    out = C.out_dir()
    g = build(pl.read_parquet(out / "alerts_enriched.parquet"), pl.read_parquet(out / "incidents.parquet"))
    save(g)
    kinds = {k: sum(1 for _, d in g.nodes(data=True) if d["kind"] == k) for k in ("incident", "alert", "container", "host", "app")}
    print(f"evidence graph: {g.number_of_nodes():,} nodes, {g.number_of_edges():,} edges {kinds} -> {out / 'evidence_graph.json'}")


if __name__ == "__main__":
    main()
