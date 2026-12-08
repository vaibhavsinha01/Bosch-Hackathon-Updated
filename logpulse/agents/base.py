"""Shared message type, trace bus and read-only data store for the agents."""
from __future__ import annotations

import json
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import polars as pl

from logpulse import config as C

APP_RX = re.compile(r"(?:application_)?(\d{13}_\d{4})")
TRACE_FILE = "agent_trace.jsonl"


def find_app(text: str) -> str | None:
    m = APP_RX.search(text or "")
    return f"application_{m.group(1)}" if m else None


@dataclass
class Message:
    id: str
    sender: str
    kind: str            # finding | hypothesis | critique | action | answer | route
    summary: str
    payload: dict = field(default_factory=dict)
    confidence: float | None = None
    evidence: list[str] = field(default_factory=list)
    round: int = 0
    at: str = field(default_factory=lambda: time.strftime("%Y-%m-%dT%H:%M:%S"))


class Bus:
    """Ordered message log. Every agent reads from it and posts to it; the whole
    log is the explanation of an answer."""

    def __init__(self) -> None:
        self.messages: list[Message] = []

    def post(self, sender: str, kind: str, summary: str, payload: dict | None = None,
             confidence: float | None = None, evidence: list[str] | None = None, round: int = 0) -> Message:
        m = Message(f"m{len(self.messages) + 1}", sender, kind, summary, payload or {}, confidence,
                    evidence or [], round)
        self.messages.append(m)
        return m

    def last(self, sender: str, kind: str | None = None) -> Message | None:
        for m in reversed(self.messages):
            if m.sender == sender and (kind is None or m.kind == kind):
                return m
        return None

    def save(self, request: str, path: Path | None = None) -> Path:
        path = path or (C.PROC / TRACE_FILE)
        path.parent.mkdir(parents=True, exist_ok=True)
        run = {"request": request, "at": time.strftime("%Y-%m-%dT%H:%M:%S"),
               "messages": [asdict(m) for m in self.messages]}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(run, default=str) + "\n")
        return path


class Store:
    """The Day 1/Day 2 outputs as frames. Tests build one from tiny frames."""

    def __init__(self, incidents: pl.DataFrame, alerts: pl.DataFrame, edges: pl.DataFrame,
                 recs: pl.DataFrame, preds: pl.DataFrame) -> None:
        self.incidents, self.alerts, self.edges, self.recs, self.preds = incidents, alerts, edges, recs, preds

    @classmethod
    def load(cls) -> "Store":
        out = C.out_dir()
        return cls(*(pl.read_parquet(out / f"{n}.parquet") for n in
                     ("incidents", "alerts_enriched", "leadlag_edges", "recommendations", "predictions")))
