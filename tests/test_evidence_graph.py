import polars as pl
from datetime import datetime

from logpulse.evidence_graph import build, explain


def test_explain_blames_host_with_time_ordered_alerts():
    t1, t2 = datetime(2017, 3, 1, 10, 0), datetime(2017, 3, 1, 10, 2)
    alerts = pl.DataFrame({
        "incident_id": ["I1", "I1"], "app_id": ["app1", "app1"],
        "container_id": ["c2", "c1"], "host": ["h1", "h1"],
        "window": [t2, t1], "alert_at": [t2, t1],
        "atype": ["fetch_fail", "conn_err"], "severity": ["High", "High"], "score": [0.9, 0.8],
        "evidence": [["line b"], ["line a"]], "key_line": ["kb", "ka"],
    })
    incidents = pl.DataFrame({
        "incident_id": ["I1"], "app_id": ["app1"], "start": [t1], "root_host": ["h1"],
        "root_container": ["c1"], "scope": ["host"], "target": ["h1"], "why": ["x"],
        "root_type": ["fetch_fail"], "followed_by_failure": [True],
    })
    g = build(alerts, incidents)
    out = explain(g, "I1")
    assert out["blamed"] == ["host:h1"]
    assert [a["atype"] for a in out["alerts"]] == ["conn_err", "fetch_fail"]
    assert out["alerts"][0]["evidence"] == "line a"
