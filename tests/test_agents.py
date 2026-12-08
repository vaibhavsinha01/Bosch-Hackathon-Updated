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


# ---------------------------------------------------------------- LLM paths (fake provider, no network)
def _fake(monkeypatch, reply):
    from logpulse import llm

    calls = []

    def complete(system, prompt, max_tokens=600):
        calls.append(prompt if isinstance(prompt, str) else prompt[-1]["content"])
        r = reply(len(calls), calls[-1])
        if isinstance(r, Exception):
            raise r
        return r, "fake:model"

    monkeypatch.setattr(llm, "complete", complete)
    return calls


def test_critic_can_force_a_retry_when_confidence_is_mid(monkeypatch):
    # confidence ~0.7 (> 0.6, < 0.85): rules alone would stop; the Critic says widen
    _fake(monkeypatch, lambda n, p: '{"verdict": "widen", "reason": "thin"}' if '"verdict"' in p else "x [m1]")
    _, bus = run(f"why {APP}", _store(rank_scores=(0.8, 0.62)), save=False, use_llm=True)
    assert any(m.sender == "Critic" and m.payload["verdict"] == "widen" for m in bus.messages)
    assert any("Critic asked" in m.summary for m in bus.messages if m.sender == "Supervisor")


def test_critic_cannot_lower_the_bar_below_threshold(monkeypatch):
    calls = _fake(monkeypatch, lambda n, p: '{"verdict": "accept", "reason": "ok"}')
    _, bus = run(f"why {APP}", _store(), save=False, use_llm=True)  # low confidence: rules retry regardless
    assert any("wider window" in m.summary for m in bus.messages if m.sender == "Supervisor")


def test_llm_answer_kept_only_if_citations_exist(monkeypatch):
    _fake(monkeypatch, lambda n, p: "Cause is fetch failure [m5].")
    ans, bus = run(f"why {APP}", _store(rank_scores=(0.95, 0.3)), save=False, use_llm=True)
    assert "written by fake:model" in ans
    _fake(monkeypatch, lambda n, p: "Cause is X [m99].")
    ans, bus = run(f"why {APP}", _store(rank_scores=(0.95, 0.3)), save=False, use_llm=True)
    assert "written by" not in ans and any("rejected" in m.summary for m in bus.messages)


def test_llm_outage_falls_back_to_rules(monkeypatch):
    from logpulse import llm

    _fake(monkeypatch, lambda n, p: llm.LLMUnavailable("down"))
    ans, bus = run(f"why {APP}", _store(rank_scores=(0.95, 0.3)), save=False, use_llm=True)
    assert "answer built only from the agent trace" in ans


def test_llm_provider_order_and_fallback(monkeypatch):
    from logpulse import llm

    monkeypatch.setenv("GROQ_API_KEY", "k1")
    monkeypatch.setenv("GEMINI_API_KEY", "k2")
    monkeypatch.setenv("LLM_ORDER", "groq,gemini")
    monkeypatch.setattr(llm, "DISCOVER", {})
    llm._FOUND.clear()
    seen = []

    def bad(system, msgs, mt, model, key):
        seen.append("groq")
        raise ConnectionError("x")

    def good(system, msgs, mt, model, key):
        seen.append("gemini")
        return "hello"

    monkeypatch.setitem(llm.PROVIDERS, "groq", (bad, *llm.PROVIDERS["groq"][1:]))
    monkeypatch.setitem(llm.PROVIDERS, "gemini", (good, *llm.PROVIDERS["gemini"][1:]))
    text, label = llm.complete("s", "p")
    assert text == "hello" and label.startswith("gemini:") and seen[0] == "groq"
    monkeypatch.delenv("GROQ_API_KEY")
    monkeypatch.delenv("GEMINI_API_KEY")
    try:
        llm.complete("s", "p")
        assert False
    except llm.LLMUnavailable:
        pass


def test_model_discovery_prefers_listed_models_and_skips_non_chat(monkeypatch):
    from logpulse import llm

    monkeypatch.setenv("GROQ_API_KEY", "k")
    monkeypatch.delenv("GROQ_MODELS", raising=False)
    llm._FOUND.clear()
    monkeypatch.setattr(llm, "_post", lambda url, h, body: {"data": [
        {"id": "whisper-large-v3"}, {"id": "llama-3.1-8b-instant"}, {"id": "openai/gpt-oss-120b"},
        {"id": "meta/llama-guard-4"}, {"id": "old-model", "active": False}]})
    got = llm.candidates("groq")
    assert got[0] == "qwen/qwen3.8-27b"  # the configured pick stays first
    assert got[1] == "openai/gpt-oss-120b" and "whisper-large-v3" not in got and "old-model" not in got


# ---------------------------------------------------------------- LangGraph engine and A2A endpoint
def test_graph_engine_matches_loop_engine():
    import pytest

    pytest.importorskip("langgraph")
    st = _store()  # low confidence: both engines must retry the same way
    a1, b1 = run(f"why {APP}", st, save=False, engine="loop")
    a2, b2 = run(f"why {APP}", st, save=False, engine="graph")
    sig = lambda b: [(m.sender, m.kind, m.round) for m in b.messages]  # noqa: E731
    assert sig(b1) == sig(b2) and a1 == a2


def test_a2a_card_and_message_send():
    import json as j
    import threading
    import urllib.request
    from dataclasses import asdict

    from logpulse.agents import a2a

    def handler(q):
        ans, bus = run(q, _store(rank_scores=(0.95, 0.3)), save=False)
        return ans, [asdict(m) for m in bus.messages]

    srv = a2a.make_server(handler, port=0)
    port = srv.server_address[1]
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        card = j.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/.well-known/agent-card.json"))
        assert card["name"] == "LogPulse" and any(s["id"] == "root-cause" for s in card["skills"])
        task = a2a.ask(f"http://127.0.0.1:{port}/", f"why did {APP} fail?")
        assert task["status"]["state"] == "completed"
        assert APP in task["artifacts"][0]["parts"][0]["text"]
        assert task["artifacts"][1]["parts"][0]["data"]["messages"][0]["sender"] == "Supervisor"
        try:
            a2a.ask(f"http://127.0.0.1:{port}/", "   ")
            assert False
        except RuntimeError:
            pass
    finally:
        srv.shutdown()


def test_ttl_is_between_bounds_and_only_for_medium_risk():
    from logpulse.ttl import ttl_min

    assert ttl_min(0.1, 0.2) is None
    assert 2.4 <= ttl_min(0.8, 0.8) <= 2.6 and 7.4 <= ttl_min(0.0, 0.8) <= 7.6
