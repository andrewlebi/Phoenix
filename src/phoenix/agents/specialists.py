import re
from collections.abc import Callable
from functools import partial
from typing import TypedDict

from phoenix.agents.state import AgentName, Finding, PhoenixState
from phoenix.safety.monitoring import span
from phoenix.tools._common import ToolResult, result
from phoenix.tools.company import search_company_news
from phoenix.tools.events import get_upcoming_events, search_sec_filings, search_world_events
from phoenix.tools.glossary import search_financial_glossary
from phoenix.tools.market import get_market_context
from phoenix.tools.sentiment import get_news_coverage, get_news_sentiment, get_top_stories, recent_report


class SpecialistUpdate(TypedDict):
    findings: list[Finding]


def _run(agent: AgentName, calls: dict[str, Callable[[], ToolResult]]) -> SpecialistUpdate:
    findings: list[Finding] = []
    with span(agent) as timing:
        for name, call in calls.items():
            with span(name) as tool:
                try:
                    output = call()
                except Exception:
                    output = result("error")
                tool["status"] = output["status"]
                tool["article_ids"] = [s.get("source_id") for s in output["sources"] if isinstance(s, dict)]
            if output["status"] == "error":
                output = result("error", error="The tool could not complete this request.")
            findings.append(Finding(
                agent=agent,
                status=output["status"],
                data={**output["data"], "tool": name},
                sources=output["sources"],
                error=output["error"],
            ))
        statuses = {f["status"] for f in findings}
        timing["status"] = next(iter(statuses)) if len(statuses) == 1 else "partial"
    return {"findings": findings}


def _missing_security() -> ToolResult:
    return result("insufficient_evidence", {"reason": "A ticker and exchange are required."})


def _news_calls(state: PhoenixState) -> dict[str, Callable[[], ToolResult]]:
    question = state["question"]
    symbol, exchange = state.get("symbol"), state.get("exchange")
    calls: dict[str, Callable[[], ToolResult]] = {
        "search_world_events": partial(search_world_events, question)
    }
    if symbol and exchange:
        calls["search_company_news"] = partial(search_company_news, question, symbol, exchange)
    return calls


def market_agent(state: PhoenixState) -> SpecialistUpdate:
    symbol, exchange = state.get("symbol"), state.get("exchange")
    calls = _news_calls(state)
    calls["get_market_context"] = (
        partial(get_market_context, symbol, exchange) if symbol and exchange else _missing_security
    )
    return _run("market", calls)


def events_agent(state: PhoenixState) -> SpecialistUpdate:
    symbol, exchange = state.get("symbol"), state.get("exchange")
    if (symbol and re.search(r"\b(?:latest|recent|newest|last)\b", state["question"], re.I)
            and re.search(r"\b(?:sec )?filings?\b", state["question"], re.I)
            and not re.search(r"\b(?:news|headlines?|compare|sentiment)\b", state["question"], re.I)):
        return _run("events", {"search_sec_filings": partial(search_sec_filings, symbol)})
    if symbol and exchange and state.get("news_ids") and re.search(
        r"\b(news|headlines?|happening|going on|updates?|developments?|sentiment|tone)\b",
        state["question"], re.I,
    ) and not re.search(r"\b(sec|filings?|10-?[kq]|8-?k)\b", state["question"], re.I):
        if "sentiment_sample" in state:
            return _run("events", {"recent_report": lambda: state["sentiment_sample"]})
        return _run("events", {"recent_report": partial(recent_report, symbol, exchange, state["news_ids"])})
    calls = _news_calls(state)
    if symbol:
        calls["search_sec_filings"] = partial(search_sec_filings, symbol)
        if not state.get("exchange"):
            calls["search_company_news"] = _missing_security
    return _run("events", calls)


def sentiment_agent(state: PhoenixState) -> SpecialistUpdate:
    symbol, exchange = state.get("symbol"), state.get("exchange")
    if not symbol or not exchange:
        return _run("sentiment", {"get_news_sentiment": _missing_security})
    if "sentiment_sample" in state:
        return _run("sentiment", {"get_news_sentiment": lambda: state["sentiment_sample"]})
    if state.get("news_ids"):
        return _run("sentiment", {
            "get_news_sentiment": partial(recent_report, symbol, exchange, state["news_ids"])
        })
    return _run("sentiment", {
        "get_news_sentiment": partial(get_news_sentiment, symbol, exchange),
        "get_news_coverage": partial(get_news_coverage, symbol, exchange),
        "get_top_stories": partial(get_top_stories, symbol, exchange),
    })


def outlook_agent(state: PhoenixState) -> SpecialistUpdate:
    calls = _news_calls(state)
    calls["get_upcoming_events"] = partial(get_upcoming_events, state.get("symbol"))
    return _run("outlook", calls)


def explainer_agent(state: PhoenixState) -> SpecialistUpdate:
    return _run("explainer", {
        "search_financial_glossary": partial(search_financial_glossary, state["question"]),
    })
