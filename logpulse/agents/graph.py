"""LangGraph engine: the same agents as graph nodes, the retry loop as a conditional edge.

START -> route -> survey -> (incident?) -> root -> review <-> widen -> recommend -> advise -> END
`python -m logpulse.agents --engine graph "..."`; `python -m logpulse.agents.graph` prints the diagram.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph

from logpulse.agents.agents import Advisor, Correlator, Critic, LogAnalyst, Predictor, Recommender, RootCause
from logpulse.agents.base import Bus, Store, find_app
from logpulse.agents.supervisor import CONF_OK, CRITIC_BAND, WIDEN


class State(TypedDict, total=False):
    request: str
    app: str
    inc: dict | None
    conf: float
    extra: list
    rnd: int
    retry: bool
    answer: str


def build(store: Store, bus: Bus, use_llm: bool = False):
    rc, corr = RootCause(), Correlator()

    def route(s: State) -> State:
        app = find_app(s["request"])
        if app is None:
            app = Predictor().top_apps(store, 1)[0]
            bus.post("Supervisor", "route", f"No application named; picking the highest-risk one: {app}.")
        else:
            bus.post("Supervisor", "route", f"Request is about {app}.")
        return {"app": app, "rnd": 0, "extra": []}

    def survey(s: State) -> State:
        LogAnalyst().run(store, bus, s["app"])
        inc = corr.run(store, bus, s["app"])
        Predictor().run(store, bus, s["app"])
        return {"inc": inc}

    def root(s: State) -> State:
        return {"conf": rc.run(store, bus, s["inc"])}

    def review(s: State) -> State:
        rnd, conf = s["rnd"] + 1, s["conf"]
        if rnd > len(WIDEN):
            if conf < CONF_OK:
                bus.post("Supervisor", "route", f"Retry budget used; final confidence {conf:.2f}.")
            return {"retry": False}
        why = None
        if conf < CONF_OK:
            why = f"Root-cause confidence {conf:.2f} < {CONF_OK}"
        elif use_llm and conf < CRITIC_BAND and Critic().run(bus, s["inc"], rnd) == "widen":
            why = f"Critic asked for more evidence at confidence {conf:.2f}"
        if why is None:
            return {"retry": False}
        bus.post("Supervisor", "route", f"{why}: asking Correlator for a wider window (round {rnd}).", round=rnd)
        return {"retry": True, "rnd": rnd}

    def widen(s: State) -> State:
        got = corr.widen(store, bus, s["inc"], WIDEN[s["rnd"] - 1], s["rnd"])
        if not set(got["extra_types"]) - set(s["extra"]):
            bus.post("Supervisor", "route", "Widening found nothing new; stopping.", round=s["rnd"])
            return {"retry": False}
        return {"extra": got["extra_types"], "conf": rc.run(store, bus, s["inc"], got["extra_types"], s["rnd"])}

    def recommend(s: State) -> State:
        hyp = bus.last("RootCause", "hypothesis")
        Recommender().run(store, bus, s["inc"], hyp.payload.get("root_type") if hyp else None)
        return {}

    def advise(s: State) -> State:
        return {"answer": Advisor().run(bus, s["request"], s["app"], use_llm)}

    g = StateGraph(State)
    for name, fn in (("route", route), ("survey", survey), ("root", root), ("review", review),
                     ("widen", widen), ("recommend", recommend), ("advise", advise)):
        g.add_node(name, fn)
    g.add_edge(START, "route")
    g.add_edge("route", "survey")
    g.add_conditional_edges("survey", lambda s: "root" if s.get("inc") else "advise", ["root", "advise"])
    g.add_edge("root", "review")
    g.add_conditional_edges("review", lambda s: "widen" if s["retry"] else "recommend", ["widen", "recommend"])
    g.add_conditional_edges("widen", lambda s: "review" if s.get("retry", True) else "recommend",
                            ["review", "recommend"])
    g.add_edge("recommend", "advise")
    g.add_edge("advise", END)
    return g.compile()


def run_graph(request: str, store: Store, bus: Bus, use_llm: bool = False) -> str:
    return build(store, bus, use_llm).invoke({"request": request})["answer"]


if __name__ == "__main__":
    print(build(Store.__new__(Store), Bus()).get_graph().draw_mermaid())
