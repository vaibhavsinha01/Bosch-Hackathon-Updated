import json
from datetime import datetime, timedelta

import polars as pl

from logpulse.agents import Store, run
from logpulse.agents.base import Bus

T0 = datetime(2017, 3, 29, 12, 0)
APP = "application_1485248649253_0001"


def _store(rank_scores=(0.5, 0.48), types=("fetch_fail", "conn_err"), pattern="memory", extra_alert=True) -> Store:
    ranking = json.dumps([
        {"atype": t, "score": s, "host": f"h{i}", "container_id": f"c{i}", "evidence": f"ev{i}"}
        for i, (t, s) in enumerate(zip(types, rank_scores))])
    inc = pl.DataFrame([{
        "incident_id": "i1", "app_id": APP, "attempt": 1, "start": T0, "end": T0 + timedelta(minutes=5),
        "n_alerts": 2, "n_containers": 2, "n_hosts": 2, "types": list(types), "scope": "application",
        "target": APP, "why": "w", "ranking": ranking, "followed_by_failure": True}])
    rows = [{"app_id": APP, "container_id": "c0", "alert_at": T0, "atype": types[0], "severity": "High",
             "key_line": "boom", "incident_id": "i1"}]
    if extra_alert:
        rows.append({"app_id": APP, "container_id": "c9", "alert_at": T0 - timedelta(minutes=10),
                     "atype": "memory_pressure", "severity": "Low", "key_line": "x", "incident_id": "other"})
    alerts = pl.DataFrame(rows)
    edges = pl.DataFrame([{"a": "memory_pressure", "b": "fetch_fail", "lift": 5.0, "edge": True}])
    recs = pl.DataFrame([{"incident_id": "i1", "rank": 1, "pattern": pattern, "title": "T", "actions": ["do a", "do b"],
                          "confidence": 0.5, "eta_min": 2.0, "eta_n": 3}])
    preds = pl.DataFrame([{"app_id": APP, "window": T0, "risk10": 0.8, "tier": "High", "fail_time": T0,
                           "reasons": ["r"]},
                          {"app_id": "application_1485248649253_0002", "window": T0, "risk10": 0.1, "tier": "Low",
                           "fail_time": None, "reasons": []}])
    return Store(inc, alerts, edges, recs, preds)


def test_routes_to_top_risk_app_when_none_named():
    ans, bus = run("what is most at risk?", _store(rank_scores=(0.95, 0.3)), save=False)
    assert APP in ans
    assert "picking the highest-risk" in bus.messages[0].summary


def test_low_confidence_triggers_widening_and_stops():
    _, bus = run(f"why did {APP} fail", _store(), save=False)
    routes = [m.summary for m in bus.messages if m.sender == "Supervisor"]
    assert any("wider window" in r for r in routes)
    rc = [m for m in bus.messages if m.sender == "RootCause"]
    assert 2 <= len(rc) <= 3  # first pass + at most two retries
    assert rc[-1].confidence >= rc[0].confidence


def test_no_retry_when_confident():
    _, bus = run(f"why did {APP} fail", _store(rank_scores=(0.95, 0.3)), save=False)
    assert len([m for m in bus.messages if m.sender == "RootCause"]) == 1


def test_retry_stops_when_nothing_new():
    _, bus = run(f"why did {APP} fail", _store(extra_alert=False), save=False)
    assert any("found nothing new" in m.summary for m in bus.messages)


def test_recommender_rejects_unsupported_action():
    # memory runbook, but the incident has no memory evidence
    _, bus = run(f"why {APP}", _store(rank_scores=(0.95, 0.3), pattern="memory"), save=False)
    rec = [m for m in bus.messages if m.sender == "Recommender"]
    assert rec[0].kind == "critique" and rec[0].payload["verified"] is False
    _, bus = run(f"why {APP}", _store(rank_scores=(0.95, 0.3), pattern="shuffle"), save=False)
    assert [m for m in bus.messages if m.sender == "Recommender"][0].kind == "action"


def test_trace_is_saved(tmp_path):
    bus = Bus()
    bus.post("A", "finding", "hello", confidence=0.5)
    p = bus.save("q", tmp_path / "t.jsonl")
    rec = json.loads(p.read_text().splitlines()[0])
    assert rec["request"] == "q" and rec["messages"][0]["sender"] == "A"
