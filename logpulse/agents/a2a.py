"""Minimal A2A (Agent2Agent) endpoint: LogPulse as a remote agent other agents can call.

Implements the synchronous core of the protocol: an Agent Card at /.well-known/agent-card.json and
JSON-RPC 2.0 `message/send` + `tasks/get`. No streaming or push notifications.

  python -m logpulse.agents.a2a serve [--port 9999] [--engine graph]
  python -m logpulse.agents.a2a ask "Why did application_1485248649253_0056 fail?" [--url http://localhost:9999]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
import uuid
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Callable

CARD_PATHS = ("/.well-known/agent-card.json", "/.well-known/agent.json")
SKILLS = [
    {"id": "analyse-logs", "name": "Log analyst", "description": "Summarises anomalous windows of an application.",
     "tags": ["logs", "anomaly"], "examples": ["What looks wrong in application_1485248649253_0056?"]},
    {"id": "correlate-events", "name": "Correlator", "description": "Groups alerts into incidents; widens the time window on request.",
     "tags": ["correlation", "incident"]},
    {"id": "predict-failure", "name": "Predictor", "description": "Failure risk for the next 10 minutes with a rough time to failure.",
     "tags": ["prediction", "risk"]},
    {"id": "root-cause", "name": "Root cause", "description": "Ranks the most likely root cause with confidence and evidence.",
     "tags": ["rca"], "examples": ["Why did application_1485248649253_0056 fail?"]},
    {"id": "recommend-actions", "name": "Recommender", "description": "Runbook actions checked against the evidence.",
     "tags": ["remediation"]},
]


def agent_card(url: str) -> dict:
    return {"protocolVersion": "0.3.0", "name": "LogPulse", "version": "1.0.0", "url": url,
            "description": "Predictive incident intelligence for Spark logs: detects anomalies, correlates incidents, "
                           "predicts failures and recommends verified actions, with a cited trace.",
            "preferredTransport": "JSONRPC", "capabilities": {"streaming": False, "pushNotifications": False},
            "defaultInputModes": ["text/plain"], "defaultOutputModes": ["text/plain", "application/json"],
            "skills": SKILLS}


def _err(rid, code: int, msg: str) -> dict:
    return {"jsonrpc": "2.0", "id": rid, "error": {"code": code, "message": msg}}


def make_server(handler: Callable[[str], tuple[str, list]], host: str = "127.0.0.1", port: int = 9999) -> ThreadingHTTPServer:
    """handler(request_text) -> (answer_text, trace_messages)."""
    tasks: dict[str, dict] = {}

    class H(BaseHTTPRequestHandler):
        def _send(self, obj, code=200):
            body = json.dumps(obj, default=str).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path in CARD_PATHS:
                self._send(agent_card(f"http://{self.headers.get('Host', f'{host}:{port}')}/"))
            else:
                self._send({"error": "not found"}, 404)

        def do_POST(self):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            except ValueError:
                return self._send(_err(None, -32700, "parse error"))
            rid, method, params = req.get("id"), req.get("method"), req.get("params") or {}
            if method == "message/send":
                msg = params.get("message") or {}
                text = " ".join(p.get("text", "") for p in msg.get("parts", []) if p.get("kind", "text") == "text").strip()
                if not text:
                    return self._send(_err(rid, -32602, "message needs a text part"))
                answer, trace = handler(text)
                tid = str(uuid.uuid4())
                tasks[tid] = {
                    "kind": "task", "id": tid, "contextId": msg.get("contextId") or str(uuid.uuid4()),
                    "status": {"state": "completed", "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())},
                    "history": [msg],
                    "artifacts": [
                        {"artifactId": str(uuid.uuid4()), "name": "answer", "parts": [{"kind": "text", "text": answer}]},
                        {"artifactId": str(uuid.uuid4()), "name": "agent-trace",
                         "parts": [{"kind": "data", "data": {"messages": trace}}]}]}
                self._send({"jsonrpc": "2.0", "id": rid, "result": tasks[tid]})
            elif method == "tasks/get":
                t = tasks.get(params.get("id"))
                self._send({"jsonrpc": "2.0", "id": rid, "result": t} if t else _err(rid, -32001, "task not found"))
            else:
                self._send(_err(rid, -32601, f"method not found: {method}"))

        def log_message(self, *a):  # quiet
            pass

    return ThreadingHTTPServer((host, port), H)


def ask(url: str, text: str, timeout: float = 120.0) -> dict:
    """A2A client: send one message, return the Task."""
    body = {"jsonrpc": "2.0", "id": 1, "method": "message/send",
            "params": {"message": {"kind": "message", "role": "user", "messageId": str(uuid.uuid4()),
                                   "parts": [{"kind": "text", "text": text}]}}}
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        out = json.loads(r.read())
    if "error" in out:
        raise RuntimeError(out["error"]["message"])
    return out["result"]


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("serve", "ask"))
    ap.add_argument("text", nargs="?", default="Why did application_1485248649253_0056 fail?")
    ap.add_argument("--port", type=int, default=9999)
    ap.add_argument("--url", default="http://127.0.0.1:9999/")
    ap.add_argument("--engine", choices=("loop", "graph"), default="loop")
    ap.add_argument("--no-llm", action="store_true")
    a = ap.parse_args()
    if a.cmd == "ask":
        t = ask(a.url, a.text)
        print(f"[{t['status']['state']}] task {t['id']}\n\n{t['artifacts'][0]['parts'][0]['text']}")
        return
    from logpulse.agents.base import Store
    from logpulse.agents.supervisor import run

    store = Store.load()

    def handler(q: str):
        ans, bus = run(q, store, save=True, use_llm=not a.no_llm, engine=a.engine)
        return ans, [asdict(m) for m in bus.messages]

    srv = make_server(handler, port=a.port)
    print(f"LogPulse A2A agent on http://127.0.0.1:{a.port}/  card: /.well-known/agent-card.json  (Ctrl+C to stop)")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
