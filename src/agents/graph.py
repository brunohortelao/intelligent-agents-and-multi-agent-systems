from dataclasses import dataclass
from typing import Callable, TypedDict

from langgraph.graph import END, START, StateGraph

from agents.coordinator import build_report


class GraphState(TypedDict, total=False):
    case: dict
    quality: dict
    uncertainty: dict
    second: dict
    first_decision: dict
    final_decision: dict
    report: dict


@dataclass
class AgentFns:
    quality: Callable[[dict], dict]
    uncertainty: Callable[[dict], dict]
    second_opinion: Callable[[dict], dict]
    coordinate_first: Callable[[dict], dict]
    coordinate_final: Callable[[dict], dict]


def build_graph(fns: AgentFns):
    def quality_node(state: GraphState) -> dict:
        return {"quality": fns.quality(state)}

    def uncertainty_node(state: GraphState) -> dict:
        return {"uncertainty": fns.uncertainty(state)}

    def coordinate_node(state: GraphState) -> dict:
        return {"first_decision": fns.coordinate_first(state)}

    def second_node(state: GraphState) -> dict:
        return {"second": fns.second_opinion(state)}

    def finalize_node(state: GraphState) -> dict:
        second = state.get("second")
        if second:
            decision = dict(fns.coordinate_final(state))
            if decision.get("decision") not in {"accept", "abstain"}:
                decision["decision"] = "abstain"
                decision["coerced"] = True
                decision["rationale"] = (
                    decision.get("rationale", "") + " Decisão fora do conjunto permitido; o caso foi referenciado."
                ).strip()
        else:
            decision = dict(state["first_decision"])
            if decision.get("decision") == "second_opinion":
                decision["decision"] = "abstain"
                decision["coerced"] = True
                decision["rationale"] = (
                    decision.get("rationale", "") + " A segunda opinião não chegou a correr; o caso foi referenciado."
                ).strip()
        report = build_report(state["case"], decision, state["quality"], state["uncertainty"], second)
        return {"final_decision": decision, "report": report}

    def route(state: GraphState) -> str:
        if state["first_decision"]["decision"] == "second_opinion":
            return "second_opinion"
        return "finalize"

    graph = StateGraph(GraphState)
    graph.add_node("quality", quality_node)
    graph.add_node("uncertainty", uncertainty_node)
    graph.add_node("coordinate", coordinate_node)
    graph.add_node("second_opinion", second_node)
    graph.add_node("finalize", finalize_node)
    graph.add_edge(START, "quality")
    graph.add_edge("quality", "uncertainty")
    graph.add_edge("uncertainty", "coordinate")
    graph.add_conditional_edges(
        "coordinate",
        route,
        {"second_opinion": "second_opinion", "finalize": "finalize"},
    )
    graph.add_edge("second_opinion", "finalize")
    graph.add_edge("finalize", END)
    return graph.compile()


def make_llm_agents(llm, score_second: Callable[[str], dict[str, float]]) -> AgentFns:
    from agents.coordinator import run_final_decision, run_first_decision
    from agents.quality import run_quality_agent
    from agents.second_opinion import run_second_opinion_agent
    from agents.uncertainty import run_uncertainty_agent

    def quality(state: dict) -> dict:
        return run_quality_agent(llm, state["case"])

    def uncertainty(state: dict) -> dict:
        return run_uncertainty_agent(llm, state["case"])

    def second_opinion(state: dict) -> dict:
        image_id = state["case"]["image_id"]
        second_probs = score_second(image_id)
        return run_second_opinion_agent(llm, state["case"]["probs"], second_probs)

    def coordinate_first(state: dict) -> dict:
        return run_first_decision(llm, state["case"], state["quality"], state["uncertainty"])

    def coordinate_final(state: dict) -> dict:
        return run_final_decision(
            llm, state["case"], state["quality"], state["uncertainty"], state["second"]
        )

    return AgentFns(quality, uncertainty, second_opinion, coordinate_first, coordinate_final)


def run_case(app, case: dict) -> dict:
    if "dx" in case or "lesion_id" in case:
        raise RuntimeError("O caso enviado aos agentes não pode incluir o diagnóstico real.")
    result = app.invoke({"case": case})
    return result["report"]
