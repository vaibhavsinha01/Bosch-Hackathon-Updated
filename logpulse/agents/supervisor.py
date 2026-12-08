"""Supervisor: decides who runs next, loops while root-cause confidence is low."""
from __future__ import annotations

import argparse
import sys

from logpulse.agents.agents import Advisor, Correlator, Critic, LogAnalyst, Predictor, Recommender, RootCause
from logpulse.agents.base import Bus, Store, find_app

CONF_OK = 0.6
CRITIC_BAND = 0.85  # between CONF_OK and this, the LLM Critic may still ask for more evidence
WIDEN = (15, 45)  # minutes added around the incident on retry 1 and 2


class Supervisor:
    def __init__(self, store: Store | None = None, use_llm: bool = False) -> None:
        self.store, self.use_llm = store or Store.load(), use_llm
        self.bus = Bus()

    def run(self, request: str) -> str:
        s, bus = self.store, self.bus
        app = find_app(request)
        if app is None:
            app = Predictor().top_apps(s, 1)[0]
            bus.post("Supervisor", "route", f"No application named; picking the highest-risk one: {app}.")
        else:
            bus.post("Supervisor", "route", f"Request is about {app}.")

        LogAnalyst().run(s, bus, app)
        inc = Correlator().run(s, bus, app)
        Predictor().run(s, bus, app)
        root_type = None
        if inc is not None:
            rc, corr = RootCause(), Correlator()
            conf = rc.run(s, bus, inc)
            extra: list[str] = []
            exhausted = True
            for rnd, minutes in enumerate(WIDEN, start=1):
                why = None
                if conf < CONF_OK:
                    why = f"Root-cause confidence {conf:.2f} < {CONF_OK}"
                elif self.use_llm and conf < CRITIC_BAND and Critic().run(bus, inc, rnd) == "widen":
                    why = f"Critic asked for more evidence at confidence {conf:.2f}"
                if why is None:
                    exhausted = False
                    break
                bus.post("Supervisor", "route", f"{why}: asking Correlator for a wider window (round {rnd}).", round=rnd)
                got = corr.widen(s, bus, inc, minutes, rnd)
                if not set(got["extra_types"]) - set(extra):
                    bus.post("Supervisor", "route", "Widening found nothing new; stopping.", round=rnd)
                    exhausted = False
                    break
                extra = got["extra_types"]
                conf = rc.run(s, bus, inc, extra, rnd)
            if exhausted and conf < CONF_OK:
                bus.post("Supervisor", "route", f"Retry budget used; final confidence {conf:.2f}.")
            hyp = bus.last("RootCause", "hypothesis")
            root_type = hyp.payload.get("root_type") if hyp else None
            Recommender().run(s, bus, inc, root_type)
        return Advisor().run(bus, request, app, self.use_llm)


def run(request: str, store: Store | None = None, save: bool = True, use_llm: bool = False,
        engine: str = "loop") -> tuple[str, Bus]:
    """engine "loop" is the plain-Python supervisor; "graph" is the same workflow on LangGraph."""
    sup = Supervisor(store, use_llm)
    if engine == "graph":
        from logpulse.agents.graph import run_graph

        answer = run_graph(request, sup.store, sup.bus, use_llm)
    else:
        answer = sup.run(request)
    if save:
        sup.bus.save(request)
    return answer, sup.bus


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("request", nargs="?", default="Which application is most at risk and what should I do?")
    ap.add_argument("--engine", choices=("loop", "graph"), default="loop", help="graph = LangGraph")
    ap.add_argument("--no-llm", action="store_true", help="rules only: no Groq/Gemini calls")
    ap.add_argument("--trace", action="store_true", help="print every agent message")
    args = ap.parse_args()
    answer, bus = run(args.request, use_llm=not args.no_llm, engine=args.engine)
    if args.trace:
        for m in bus.messages:
            c = f" ({m.confidence:.2f})" if m.confidence is not None else ""
            print(f"[{m.id}] r{m.round} {m.sender}/{m.kind}{c}: {m.summary[:200]}")
        print()
    print(answer)
