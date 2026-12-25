from operator import add
from typing import Annotated, Literal, NotRequired, TypedDict

RouteStatus = Literal["routed", "ignored", "clarify", "unsupported"]

AgentName = Literal[
    "market",
    "events",
    "sentiment",
    "outlook",
    "explainer"
]

AgentStatus = Literal[
    "success",
    "no_results",
    "insufficient_evidence",
    "error"
]

class Finding(TypedDict):
    agent: AgentName
    status: AgentStatus
    data: dict
    sources: list[dict]
    error: str | None

class PhoenixState(TypedDict):
    question: str
    symbol: str | None
    exchange: str | None
    selected_agents: list[AgentName]
    findings: Annotated[list[Finding], add]
    sources: NotRequired[list[dict]]
    news_ids: NotRequired[frozenset[int]]
    sentiment_sample: NotRequired[dict]
    sentiment_scope: NotRequired[str]
    route_status: NotRequired[RouteStatus]
    route_message: NotRequired[str | None]
