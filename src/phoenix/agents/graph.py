from langgraph.graph import END, START, StateGraph

from phoenix.agents.specialists import (
    events_agent,
    explainer_agent,
    market_agent,
    outlook_agent,
    sentiment_agent,
)
from phoenix.agents.state import AgentName, PhoenixState
from phoenix.agents.supervisor import ORDER, supervisor_node


def aggregate_findings(state: PhoenixState) -> dict[str, list[dict]]:
    sources: dict[int | str, dict] = {}
    for finding in state["findings"]:
        for source in finding["sources"]:
            sources.setdefault(source["source_id"], source)
    return {"sources": list(sources.values())}


def route_specialists(state: PhoenixState) -> list[AgentName] | str:
    if state["route_status"] != "routed":
        return END
    return state["selected_agents"]


graph = StateGraph(PhoenixState)

graph.add_node("supervisor", supervisor_node)
graph.add_node("market", market_agent)
graph.add_node("events", events_agent)
graph.add_node("sentiment", sentiment_agent)
graph.add_node("outlook", outlook_agent)
graph.add_node("explainer", explainer_agent)
graph.add_node("aggregate", aggregate_findings)

graph.add_edge(START, "supervisor")
graph.add_conditional_edges("supervisor", route_specialists, [*ORDER, END])

for agent in ORDER:
    graph.add_edge(agent, "aggregate")

graph.add_edge("aggregate", END)
workflow = graph.compile()
