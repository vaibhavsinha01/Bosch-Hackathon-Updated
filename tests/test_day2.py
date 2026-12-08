"""Day 2 agents: correlation rules, prediction labels without look-ahead,
runbook matching, and the advisor's read-only guard. Synthetic data only,
except the advisor tests, which need the built blackboard."""
from __future__ import annotations

from datetime import datetime, timedelta

import numpy as np
import polars as pl
import pytest

from logpulse import correlate as CR
from logpulse import predict as P
from logpulse import recommend as R

T0 = datetime(2017, 1, 1, 10, 0)


def _alerts(rows: list[dict]) -> pl.DataFrame:
    base = {"app_id": "application_1_0001", "attempt": 1, "is_driver": False, "blamed_execs": [], "blamed_hosts": [],
            "atype": "task_fail", "service": "Executor", "dependency": None, "key_line": "x", "severity": "High",
            "score": 0.6}
    return pl.DataFrame([{**base, **r} for r in rows])


# ------------------------------------------------------------------ correlate

def test_host_scope_when_executors_on_one_host_fail_and_others_run():
    inc = _alerts([
        {"window": T0, "container_id": "c2", "host": "h1"},
        {"window": T0 + timedelta(minutes=1), "container_id": "c3", "host": "h1"},
    ])
    alive = [("c2", "h1"), ("c3", "h1"), ("c4", "h2"), ("c5", "h2")]
    rc = CR.root_cause(inc, alive, {}, {})
    assert rc["scope"] == "host" and rc["target"] == "h1"


def test_single_executor_is_not_blamed_on_its_host():
    """A lone failure plus the driver naming its host must stay executor-local."""
    inc = _alerts([
        {"window": T0, "container_id": "c2", "host": "h1"},
        {"window": T0, "container_id": "c1", "host": "h0", "is_driver": True, "blamed_execs": ["2"],
         "blamed_hosts": ["h1"], "atype": "exec_lost"},
    ])
    emap = {("application_1_0001", 1, "2"): ("c2", "h1")}
    rc = CR.root_cause(inc, [("c2", "h1"), ("c3", "h1"), ("c4", "h2")], emap, {})
    assert rc["scope"] == "executor" and rc["target"] == "c2"


def test_application_scope_when_several_hosts_hit():
    inc = _alerts([{"window": T0, "container_id": f"c{i}", "host": f"h{i}"} for i in range(2, 5)])
    rc = CR.root_cause(inc, [(f"c{i}", f"h{i}") for i in range(2, 6)], {}, {})
    assert rc["scope"] == "application"


def test_hdfs_dependency_wins_when_the_first_alert_is_hdfs():
    inc = _alerts([
        {"window": T0, "container_id": "c2", "host": "h1", "dependency": "HDFS"},
        {"window": T0 + timedelta(minutes=2), "container_id": "c3", "host": "h2"},
    ])
    rc = CR.root_cause(inc, [("c2", "h1"), ("c3", "h2")], {}, {})
    assert rc["scope"] == "dependency" and rc["target"] == "HDFS"


def test_earliest_and_causal_type_ranks_first():
    inc = _alerts([
        {"window": T0, "container_id": "c2", "host": "h1", "atype": "memory_pressure"},
        {"window": T0 + timedelta(minutes=3), "container_id": "c2", "host": "h1", "atype": "mem_kill"},
    ])
    rc = CR.root_cause(inc, [("c2", "h1"), ("c3", "h2")], {}, {"memory_pressure": 1.0, "mem_kill": 0.0})
    assert rc["root_type"] == "memory_pressure"


def test_blame_regexes_pick_executor_and_host():
    import re
    line = "Lost task 1.0 in stage 2.0 (TID 9, h7): FetchFailed(BlockManagerId(5, mesos-slave-08, 39867), shuffleId=3"
    m = re.search(CR.BLAME_EXEC[0], line)
    assert m.group(1) == "5" and m.group(2) == "mesos-slave-08"
    assert re.search(CR.BLAME_EXEC[1], "Lost executor 12 on mesos-master-1: heartbeat").groups() == ("12", "mesos-master-1")


def test_cause_family_skips_app_failed_when_a_specific_family_is_present():
    alerts = pl.DataFrame({"app_id": ["a"], "container_id": ["c"], "window": [T0], "rule_family": ["app_failed"]})
    fams = {f"n_{k}": [0] for k in CR.FAMILY_WEIGHT}
    fams["n_app_failed"], fams["n_mem_kill"] = [1], [2]
    scores = pl.DataFrame({"app_id": ["a"], "container_id": ["c"], "window": [T0], **fams})
    out = CR.with_families(alerts, scores)
    assert out["cause_family"][0] == "mem_kill"


def test_leadlag_lift_and_edge():
    occ = []
    for k in range(6):  # A at minute 10k, B two minutes later, in 6 attempts
        occ += [{"app_id": f"a{k}", "attempt": 1, "atype": "A", "window": T0},
                {"app_id": f"a{k}", "attempt": 1, "atype": "B", "window": T0 + timedelta(minutes=2)}]
    a = pl.DataFrame(occ)
    grid = pl.DataFrame([{"app_id": f"a{k}", "attempt": 1, "window": T0 + timedelta(minutes=m)}
                         for k in range(6) for m in range(60)])
    e = CR.leadlag(a, grid, {})
    ab = e.filter((pl.col("a") == "A") & (pl.col("b") == "B")).row(0, named=True)
    assert ab["p_b_given_a"] == 1.0 and ab["lift"] > CR.MIN_LIFT and ab["edge"]
    assert e.filter((pl.col("a") == "B") & (pl.col("b") == "A")).height == 0  # B never precedes A


# ------------------------------------------------------------------ predict

def _scores(minutes: int, silence_at: int | None = None) -> pl.DataFrame:
    rows = []
    for m in range(minutes):
        for cid, drv in (("c1", True), ("c2", False)):
            rows.append({"app_id": "a", "container_id": cid, "attempt": 1, "window": T0 + timedelta(minutes=m),
                         "is_driver": drv, "is_anomaly": False, "alert_at": None,
                         "silence_hit": (cid == "c2" and m == silence_at), "score": 0.0,
                         **{c: 0 for c in P.SUMS if c not in ("alert_now",)},
                         **{c: None for c in P.MAXES}, "n_events": 10})
    return pl.DataFrame(rows, infer_schema_length=None).with_columns(
        pl.col("alert_at").cast(pl.Datetime("ms")), pl.col(P.MAXES).cast(pl.Float64))


def test_silent_exit_is_counted_only_after_the_grace_period():
    f = P.attempt_minutes(_scores(10, silence_at=3))
    known = f.filter(pl.col("silent_exits") > 0)["window"].to_list()
    assert known == [T0 + timedelta(minutes=3 + P.GRACE_MIN)]


def test_labels_drop_rows_after_failure_and_mark_the_horizon():
    f = P.attempt_minutes(_scores(30))
    fails = pl.DataFrame({"app_id": ["a"], "attempt": [1], "fail_time": [T0 + timedelta(minutes=20, seconds=30)]})
    lab = P.label(f, fails)
    assert lab["t_pred"].max() < fails["fail_time"][0]  # nothing at or after the failure
    pos = lab.filter(pl.col("y10") == 1)["window"]
    # t_pred = window + 1 min; positive when the failure is within 10 min after it
    assert pos.min() == T0 + timedelta(minutes=10) and pos.max() == T0 + timedelta(minutes=19)
    assert lab.filter(pl.col("y5") == 1).height == 5


def test_label_and_outcome_columns_are_not_features():
    f = P.label(P.attempt_minutes(_scores(5)), pl.DataFrame(
        {"app_id": ["a"], "attempt": [1], "fail_time": [T0 + timedelta(minutes=4, seconds=30)]}))
    feats = P.feature_names(f.with_columns(pl.lit(1.0).alias("weight")))
    banned = {"y5", "y10", "fail_time", "t_pred", "weight", "app_id", "window", "n_app_failed", "elapsed_min"}
    assert not banned & set(feats)
    assert all(P.feature_group(c) in P.USE_GROUPS for c in feats)


def test_folds_never_share_an_application():
    groups = np.repeat(np.arange(20), 10)
    y = (np.arange(200) % 7 == 0).astype(int)
    for tr, te in P._splits(5, y, groups):
        assert not set(groups[tr]) & set(groups[te])


def test_memory_forecast_fires_on_a_steady_rise_only():
    rows = []
    for m in range(8):
        for cid, pct in (("rise", 0.5 + 0.03 * m), ("flat", 0.5)):
            rows.append({"app_id": "a", "container_id": cid, "attempt": 1, "host": "h", "executor_id": "1",
                         "window": T0 + timedelta(minutes=m), "is_driver": False, "n_events": 5,
                         "mem_used_pct": pct, "mem_cap_mb": 1000.0})
    mf = P.memory_forecast(pl.DataFrame(rows))
    assert set(mf["container_id"]) == {"rise"}
    last = mf.sort("window").row(-1, named=True)
    assert last["eta_min"] == pytest.approx((1 - 0.71) / 0.03, rel=1e-6)


# ------------------------------------------------------------------ recommend

def test_runbook_patterns_are_complete():
    for p in R.runbook():
        assert p["actions"] and 0 < p["strength"] <= 1
        assert p.get("types") or p.get("scopes")


def test_match_prefers_the_root_cause_pattern():
    inc = {"root_type": "mem_kill", "scope": "application", "types": ["mem_kill", "fetch_fail"]}
    m = R.match(inc, "")
    assert m[0]["pattern"] == "memory" and m[0]["matched_by"] == "root cause type"
    assert m[1]["pattern"] == "shuffle" and m[1]["match_strength"] < m[0]["match_strength"]


def test_match_by_text_only_is_weaker():
    inc = {"root_type": "unusual_mix", "scope": "executor", "types": ["unusual_mix"]}
    m = {x["pattern"]: x for x in R.match(inc, "java.lang.OutOfMemoryError: Java heap space")}
    assert m["memory"]["matched_by"] == "text in the failure lines"


# ------------------------------------------------------------------ advisor (needs the blackboard)

@pytest.fixture(scope="module")
def advisor():
    from logpulse import advisor as A
    from logpulse import blackboard as B
    if not B.db_path().exists():
        pytest.skip("blackboard not built (run the pipeline)")
    return A


@pytest.mark.parametrize("q", ["drop table incidents", "select 1; select 2", "SELECT * FROM incidents; DROP TABLE x",
                               "with x as (select 1) insert into incidents select 1",
                               "select * from read_csv('/etc/hosts')"])
def test_sql_tool_is_read_only(advisor, q):
    assert advisor.sql(q).startswith("Error")


def test_sql_tool_answers_a_select(advisor):
    assert "| n |" in advisor.sql("select count(*) as n from incidents")


def test_fallback_answer_without_credentials(advisor, monkeypatch):
    for k in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_PROFILE", "ANTHROPIC_BASE_URL"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("ANTHROPIC_CONFIG_DIR", "/nonexistent")  # no `ant auth login` profile either
    monkeypatch.setenv("LLM_ORDER", "none")  # and no Groq/Gemini either
    r = advisor.ask("Which applications are at high risk?", use_cache=False)
    assert r["source"] == "rules" and "Highest-risk" in r["answer"]
