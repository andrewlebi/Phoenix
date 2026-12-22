import os
import re
from collections.abc import Iterator
from time import sleep
from uuid import uuid4

import streamlit as st

from phoenix.agents.graph import workflow
from phoenix.agents.state import PhoenixState
from phoenix.agents.supervisor import supervisor_node
from phoenix.llm import MODES
from phoenix.prompts import generate_answer
from phoenix.tools.glossary import DEFINITIONS, glossary_key
from phoenix.ui.citations import render_answer, show_sources


SECURITIES = {
    "NVDA": ("NVIDIA Corporation", "NASDAQ"),
    "MSFT": ("Microsoft Corporation", "NASDAQ"),
    "AAPL": ("Apple Inc.", "NASDAQ"),
    "JPM": ("JPMorgan Chase & Co.", "NYSE"),
    "SPY": ("State Street SPDR S&P 500 ETF Trust", "NYSE Arca"),
    "QQQ": ("Invesco QQQ Trust, Series 1", "NASDAQ"),
}
AGENTS = {
    "market": "Market context", "events": "News and filings", "sentiment": "News sentiment",
    "outlook": "Upcoming events", "explainer": "Financial glossary",
}


def _header() -> tuple[str, str]:
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.html('<div class="brand"><i class="mark"></i>Phoenix<span>Research desk</span></div>')
    symbol = right.selectbox(
        "Search company or ticker", list(SECURITIES), key="selected_symbol",
        format_func=lambda key: f"{key}  ·  {SECURITIES[key][0]}",
        icon=":material/search:", label_visibility="collapsed",
    )
    return symbol, SECURITIES[symbol][1]


def _hero(symbol: str, exchange: str) -> None:
    name = SECURITIES[symbol][0]
    st.html(f"""
        <section class="intro">
          <div class="plume mark"></div>
          <div class="identity"><strong>{symbol}</strong> {name} · {exchange}</div>
          <h1>Ask Phoenix<span>.</span></h1>
          <p>Explore financial news, understand filings and learn market terms.</p>
        </section>
    """)


def _suggestions(symbol: str) -> str:
    etf = symbol in ("SPY", "QQQ")
    options = [
        ("newspaper", "Recent news", f"What news was reported about {symbol}?"),
        ("graphic_eq", "News sentiment", f"What is the news sentiment for {symbol}?"),
        ("school", "What is an ETF?", "What is an ETF?") if etf else
        ("description", "SEC filings", f"What are the latest SEC filings for {symbol}?"),
        ("school", "Market cap", "What is market capitalization?") if etf else
        ("school", "Earnings guidance", "What is earnings guidance?"),
    ]
    selected = ""
    with st.container(key="suggestions", horizontal=True):
        for icon, label, question in options:
            if st.button(label, icon=f":material/{icon}:", key=f"suggest_{label}"):
                selected = question
    return selected


def _other_security(question: str, symbol: str) -> str | None:
    aliases = {"NVDA": "NVIDIA", "AAPL": "Apple", "MSFT": "Microsoft", "JPM": "JPMorgan"}
    for ticker in SECURITIES:
        if ticker != symbol and re.search(rf"\b({ticker}|{aliases.get(ticker, ticker)})\b", question, re.I):
            return ticker
    return None


def _research(state: PhoenixState, status) -> PhoenixState:
    reported = set()
    for update in workflow.stream(state, stream_mode="values"):
        state = update
        for agent in state.get("selected_agents", []):
            findings = [f for f in state["findings"] if f["agent"] == agent]
            if not findings or agent in reported:
                continue
            reported.add(agent)
            statuses = {f["status"] for f in findings}
            if "success" in statuses:
                outcome = "Results available" if len(statuses) == 1 else "Partial results"
            elif statuses == {"no_results"}:
                outcome = "No matches"
            else:
                outcome = "Data unavailable"
            status.write(f"{AGENTS[agent]} · {outcome}")
    return state


def _answer(state: PhoenixState) -> tuple[str, list[str]]:
    with st.status("Checking sources…", expanded=True) as status:
        try:
            output = _research(state, status)
            status.update(label="Checking evidence and preparing an answer…")
            approved = frozenset(
                int(key) for key in os.getenv("PHOENIX_APPROVED_ARTICLE_IDS", "").split(",")
                if re.fullmatch(r"[1-9]\d{0,18}", key.strip())
            )
            providers = MODES.get(os.getenv("PHOENIX_MODE", ""), ())
            term = glossary_key(state["question"])
            if term in DEFINITIONS and (not providers or not os.getenv(f"{providers[0].upper()}_API_KEY")):
                key = f"glossary:{term}"
                answer = render_answer(
                    {"claims": [{"text": DEFINITIONS[term], "source_ids": [key]}],
                     "limitations": [], "insufficient_evidence": False},
                    {key: {"evidence_type": "glossary", "term": term, "definition": DEFINITIONS[term]}},
                )
            else:
                answer = generate_answer(
                    output, eligible=providers, approved_article_ids=approved,
                    session_id=st.session_state.session_id,
                )
        except Exception:
            status.update(label="Research interrupted", state="error", expanded=False)
            return "I couldn’t complete that research. Please try again later.", []
        status.update(label="Research details", state="complete", expanded=False)
    return answer


def _chunks(text: str) -> Iterator[str]:
    for chunk in re.findall(r"\S+\s*", text):
        yield chunk
        sleep(0.022)


def _question(question: str) -> None:
    with st.chat_message("user", avatar=":material/person:"):
        st.text(question)


def _reply(answer: str, refs: list[str], animate: bool = False) -> None:
    with st.chat_message("assistant", avatar=":material/local_fire_department:"):
        if animate:
            st.write_stream(_chunks(answer))
        else:
            st.markdown(answer)
        show_sources(refs)


def render_chat() -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid4().hex
        st.session_state.conversations = {}
    symbol, exchange = _header()
    history = st.session_state.conversations.setdefault((symbol, exchange), [])
    _hero(symbol, exchange)
    with st.container(horizontal=True, vertical_alignment="center", key="controls"):
        st.caption("RESEARCH CHAT")
        instant = st.toggle("Instant replies", key="instant", help="Skip the typing animation.")
        if st.button("Clear chat", icon=":material/delete_sweep:"):
            history.clear()
    for previous, answer, refs in history:
        _question(previous)
        _reply(answer, refs)
    pending = st.container()
    suggestion = _suggestions(symbol)
    with st.container(key="composer"):
        question = (st.chat_input(f"Ask about {symbol} or a financial concept…",
                                  key=f"question_{symbol}") or suggestion).strip()
    st.caption("AI-generated research can contain errors. Check the sources. Keep personal financial details private.")
    if not question:
        return
    state = PhoenixState(question=question, symbol=symbol, exchange=exchange,
                         selected_agents=[], findings=[])
    route = supervisor_node(state)
    with pending:
        if route["route_status"] != "routed":
            if route["route_message"]:
                st.info(route["route_message"])
            return
        other = _other_security(question, symbol)
        if other:
            st.info(f"This chat covers {symbol}. Select {other} above to research it separately.")
            return
        _question(question)
        answer, refs = _answer(state)
        history.append((question, answer, refs))
        del history[:-12]
        with st.container(key="new_reply" if not instant else "instant_reply"):
            _reply(answer, refs, animate=not instant)
