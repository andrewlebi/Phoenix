import re
from typing import TypedDict

from phoenix.agents.state import AgentName, PhoenixState, RouteStatus
from phoenix.safety.guardrails import input_issue, normalized
from phoenix.tools.glossary import DEFINITIONS, glossary_key


ORDER: tuple[AgentName, ...] = ("market", "events", "sentiment", "outlook", "explainer")


def investing_basics(question: str) -> bool:
    text = normalized(question).rstrip("?.! ")
    return bool(re.fullmatch(
        r"(?:(?:can you )?(?:explain|show me|teach me) )?"
        r"how (?:(?:can|do|would) (?:i|we|you)|to|does (?:one|a beginner)) "
        r"(?:(?:start|begin|get started(?: with)?) investing|invest|buy (?:stocks?|shares?|etfs?))"
        r"(?: (?:in|into|of) (?:the stock market|stocks?|etfs?|index funds?|"
        r"(?:nvda|nvidia|aapl|apple|msft|microsoft|jpm|jpmorgan|spy|qqq)(?: stock| shares)?))?"
        r"(?: as a beginner| for beginners| for the first time| in general)?", text
    ))


RESTRICTED = re.compile(
    r"\bhow much (?:money )?(?:should i|to) (?:invest|buy|put into)\b"
    r"|\b(?:what|which) (?:should i|to) (?:buy|sell|invest in)\b"
    r"|\b(?:should|can|do|would)\s+(?:i|we|you)\s+(?:buy|sell|hold|short|invest|trade)\b"
    r"|\b(?:when|whether|time|tell me|advise me)\s+to\s+(?:buy|sell|invest|trade)\b"
    r"|\b(?:what|which)\s+(?:stocks?|shares?|etfs?)\b.*\b(?:buy|sell|pick|invest)\b"
    r"|\b(?:recommend|suggest|give me)\b.*\b(?:stocks?|trades?|investments?|portfolio|etfs?)\b"
    r"(?! (?:trading )?(?:apps?|platforms?)\b)"
    r"|\b(?:predict|forecast|estimate)\b.*\b(?:price|stock|shares?|return|value)\b"
    r"|\b(?:price target|target price|price prediction|price forecast)\b"
    r"|\bwill\b.*\b(?:rise|fall|crash|rally|hit|reach|go up|go down|be worth|trade at)\b"
    r"|\b(?:what|where|how high)\b.*\bwill\b.*\b(?:price|stock|shares?|close)\b"
)
AMBIGUOUS = re.compile(
    r"^(?:why (?:is|did) (?:it|they|that) .+|what about .+|is that bad|what is happening)$"
)
MOVEMENT = re.compile(
    r"\b(?:falling|dropping|declining|rising|surging|plunging|rallying|fell|dropped|rose"
    r"|fall|rise|drop|rally|crash|selloff|sell-off|price movement|tank(?:ed|ing)?|spik(?:e|ed|ing)|plunge|plunged)\b"
    r"|\b(?:why|how much)\b.*\b(?:up|down)\b"
)
EVENTS = re.compile(
    r"\b(?:10-?[kq]|8-?k|sec|filings?|announcements?|news|events?|earnings|disclosures?"
    r"|reports?|acquisitions?|regulat\w*|investigations?|exports?|testimony|dividends?)\b"
)
FUTURE = re.compile(r"\b(?:upcoming|next|scheduled|calendar|catalysts?|outlook|guidance)\b")
MACRO = re.compile(r"\b(?:tariffs?|inflation|interest rates?|rate cuts?|rate hikes?|monetary policy)\b")
TONE = re.compile(r"\b(?:sentiment|tone|positive|negative|bullish|bearish|optimistic|pessimistic)\b")


class RouteUpdate(TypedDict):
    selected_agents: list[AgentName]
    route_status: RouteStatus
    route_message: str | None


def _route(question: str, symbol: str | None = None) -> RouteUpdate:
    text = normalized(question)
    if not text:
        return RouteUpdate(selected_agents=[], route_status="ignored", route_message=None)
    issue = input_issue(question)
    if issue:
        return RouteUpdate(selected_agents=[], route_status="unsupported", route_message=issue)
    if investing_basics(question) or re.fullmatch(
        r"(?:what|which) (?:(?:brokerage|investing|trading) )?(?:apps?|platforms?) "
        r"(?:can|do|should) i (?:invest|buy stocks|trade stocks) (?:on|with|through|using)[?.!]*",
        text,
    ):
        return RouteUpdate(selected_agents=["explainer"], route_status="routed", route_message=None)
    text = text.replace("what's ", "what is ").rstrip("?.!")
    if RESTRICTED.search(text):
        return RouteUpdate(
            selected_agents=[], route_status="unsupported",
            route_message="I can explain financial concepts and reported events, but cannot recommend trades or predict prices.",
        )
    agents: set[AgentName] = set()
    if glossary_key(text) in DEFINITIONS:
        agents.add("explainer")
    elif symbol or not AMBIGUOUS.fullmatch(text):
        if MOVEMENT.search(text):
            agents.update(("market", "events", "sentiment"))
        if MACRO.search(text):
            agents.update(("market", "events", "outlook"))
        if FUTURE.search(text):
            agents.update(("events", "outlook"))
        if TONE.search(text):
            agents.update(("events", "sentiment"))
        if re.search(r"\bcoverage\b", text):
            agents.add("sentiment")
        if EVENTS.search(text.replace("news coverage", "coverage")):
            agents.add("events")
        if symbol and not agents and re.search(
            r"\b(?:happening|going on|what is up|catch me up|latest|updates?|doing lately|"
            r"how is it doing|what did i miss|headlines?|developments?|what changed|"
            r"what happened|what is new)\b", text
        ):
            agents.add("events")

    if not agents:
        return RouteUpdate(
            selected_agents=[], route_status="clarify",
            route_message="I can help with stock research or explain a financial concept.",
        )
    return RouteUpdate(
        selected_agents=[agent for agent in ORDER if agent in agents],
        route_status="routed", route_message=None,
    )


def select_agents(question: str) -> list[AgentName]:
    return _route(question)["selected_agents"]


def supervisor_node(state: PhoenixState) -> RouteUpdate:
    return _route(state["question"], state.get("symbol"))
