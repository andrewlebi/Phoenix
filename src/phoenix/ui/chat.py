import os
import re
from collections.abc import Iterator
from datetime import datetime, timedelta, timezone
from time import sleep
from uuid import uuid4

import streamlit as st

from phoenix.agents.graph import workflow
from phoenix.agents.state import PhoenixState
from phoenix.agents.supervisor import MOVEMENT, supervisor_node
from phoenix.ingestion.disclosures import PUBLISHER, archive_prefix
from phoenix.ingestion.business import INDEX, TECH, LSE, business_records
from phoenix.ingestion.feeds import WIRE, WIRE_BRIEF, WIRE_NAMES, WIRE_URL
from phoenix.ingestion.sec import COMPANY_CIKS
from phoenix.ingestion.senate import NVDA_RELEASES, SENATE
from phoenix.llm import MODES
from phoenix.prompts import conversational_answer, generate_answer, reference_answer, reference_topics
from phoenix.safety.monitoring import span, trace_request
from phoenix.safety.rate_limits import RESEARCH_LIMITS
from phoenix.safety.guardrails import normalized, input_issue
from phoenix.tools._common import reader
from phoenix.tools.glossary import DEFINITIONS, glossary_key
from phoenix.tools.sentiment import sample_report
from phoenix.ui.citations import Evidence, render_answer, show_sources
from phoenix.ui.memory import CONTEXT_TURNS, Turn, follow_up, remember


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
ISSUERS = {
    "NVDA": ("NVIDIA Newsroom", "https://nvidianews.nvidia.com/"),
    "AAPL": ("Apple investor updates", "https://investor.apple.com/investor-relations/default.aspx"),
    "MSFT": ("Microsoft Investor Relations", "https://www.microsoft.com/en-us/investor"),
    "JPM": ("JPMorganChase Investor Relations", "https://www.jpmorganchase.com/ir"),
    "SPY": ("State Street SPY fund page",
            "https://www.ssga.com/us/en/intermediary/etfs/state-street-spdr-sp-500-etf-trust-spy"),
    "QQQ": ("Invesco QQQ fund page", "https://www.invesco.com/qqq-etf/en/home.html"),
}


def issuer_links(symbol: str) -> str:
    label, url = ISSUERS[symbol]
    links = f"[{label}]({url})"
    if symbol in COMPANY_CIKS:
        links += f" · [SEC filings](https://www.sec.gov/edgar/browse/?CIK={COMPANY_CIKS[symbol]})"
    return links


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
            if st.button(label, icon=f":material/{icon}:", key=f"suggest_{label}", width="stretch"):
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


def _movement(state: PhoenixState, approved: frozenset[int], evidence: Evidence) -> tuple[str, list[str]]:
    symbol = state["symbol"]
    intro = (f"I can’t verify {symbol}’s price movement or its cause. "
             "Check the TradingView chart’s time range and data delay first.")
    snapshot = st.session_state.get("news_snapshots", {}).get((symbol, state["exchange"]), {})
    now = datetime.now(timezone.utc)
    cutoff = now - timedelta(hours=24)
    sources = {}
    claims = []
    for row in snapshot.get("rows", []):
        key, stamp = row["article_id"], row["published_at"]
        if key not in approved or not stamp or not cutoff <= stamp <= now or input_issue(row["headline"]):
            continue
        sources[key] = {k: row[k] for k in ("url", "publisher", "headline")}
        sources[key].update(evidence_type="headline", published_at=stamp.isoformat(), source_id=key)
        claims.append({"text": row["headline"], "source_ids": [key]})
        if len(claims) == 3:
            break
    if not claims:
        return intro + " I have no verified headlines from the past 24 hours to put it in context.", []
    text, refs = render_answer({"claims": claims, "limitations": [], "insufficient_evidence": False},
                               sources, evidence=evidence)
    return f"{intro} For context, here’s what was reported in the past 24 hours. {text}", refs


def _filtered_sentiment(state: PhoenixState, approved: frozenset[int], evidence: Evidence) -> tuple[str, list[str]]:
    symbol, exchange = state["symbol"], state["exchange"]
    snapshot = st.session_state.get("news_snapshots", {}).get((symbol, exchange), {})
    if "sample" in snapshot and snapshot["approved"] == approved:
        rows = [r for r in snapshot["sample"] if r["article_id"] in approved]
        state["sentiment_scope"] = snapshot["scope"]
        state["news_ids"] = frozenset(r["article_id"] for r in rows)
        try:
            report = sample_report(symbol, exchange, rows)
        except (ValueError, TypeError, KeyError):
            return "I couldn’t verify the selected sentiment sample. Please refresh the dashboard.", []
        if not report["data"]["scored_stories"]:
            return (f"No scored stories for {symbol} ({snapshot['scope']}). "
                    "Try a wider time range or another source."), []
        state["sentiment_sample"] = report
    return _answer(state, approved, evidence)


def _answer(state: PhoenixState, approved: frozenset[int], evidence: Evidence) -> tuple[str, list[str]]:
    with st.status("Checking sources…", expanded=True) as status:
        try:
            output = _research(state, status)
            status.update(label="Checking evidence and preparing an answer…")
            providers = MODES.get(os.getenv("PHOENIX_MODE", ""), ())
            term = glossary_key(state["question"])
            question = normalized(state["question"])
            news_only = (
                output["selected_agents"] == ["events"]
                and re.search(r"\b(news|headlines?|happening|going on|updates?)\b", question)
                and not re.search(r"\b(sec|filings?|10-?[kq]|8-?k)\b", question)
            )
            if news_only and not any(s["source_id"] in approved for s in output.get("sources", [])):
                failed = any(f["status"] == "error" and f["data"].get("tool") == "search_company_news"
                             for f in output["findings"])
                symbol = state["symbol"]
                reason = ("Some news sources were unavailable." if failed else
                          f"I don’t have approved headlines for {symbol} matching this request.")
                answer = (f"{reason} You can check these official sources directly. {issuer_links(symbol)}", [])
            elif term in DEFINITIONS and (term in {"p/e ratio", "etf vs stock"} or not providers
                                          or not os.getenv(f"{providers[0].upper()}_API_KEY")):
                key = f"glossary:{term}"
                answer = render_answer(
                    {"claims": [{"text": DEFINITIONS[term], "source_ids": [key]}],
                     "limitations": [], "insufficient_evidence": False},
                    {key: {"evidence_type": "glossary", "term": term, "definition": DEFINITIONS[term]}},
                    evidence=evidence,
                )
            else:
                answer = generate_answer(
                    output, eligible=providers, approved_article_ids=approved,
                    session_id=st.session_state.session_id,
                    evidence=evidence,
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


def _reply(answer: str, refs: list[str], method: str = "", animate: bool = False) -> None:
    with st.chat_message("assistant", avatar="🐦"):
        if animate:
            st.write_stream(_chunks(answer))
        else:
            st.markdown(answer)
        if method and method != "AI-generated answer":
            st.caption(method)
        show_sources(refs)


def _conversation(state: PhoenixState, history: list[Turn], approved: frozenset[int],
                  evidence: Evidence) -> tuple[str, list[str]]:
    text = normalized(state["question"]).strip("!.? ")
    if text in {"hi", "hey", "hello", "hi phoenix", "hey phoenix", "hello phoenix", "yo", "hey there", "good morning"}:
        return f"Hi! What would you like to know about {state['symbol']} or investing in general?", []
    if text in {"thanks", "thank you", "thx", "thanks phoenix", "ty", "thanks a lot", "thank you phoenix"}:
        return "You’re welcome!", []
    previous = next((turn.evidence for turn in reversed(history[-CONTEXT_TURNS:])
                     if turn.evidence and turn.evidence.sources), Evidence())
    providers = MODES.get(os.getenv("PHOENIX_MODE", ""), ())
    with st.spinner("Thinking…"):
        return conversational_answer(state, previous, approved, providers,
                                     st.session_state.session_id, evidence)


@st.cache_data(ttl=300, show_spinner=False, max_entries=12)
def disclosure_ids(symbol: str, exchange: str, target: str) -> frozenset[int]:
    with reader() as conn:
        rows = conn.execute("""
            SELECT a.id, a.url, a.publisher FROM public.articles a
            JOIN public.article_tickers x ON x.article_id = a.id
            JOIN public.tickers t ON t.id = x.ticker_id
            WHERE t.symbol = %s AND t.exchange = %s AND t.is_active AND a.publisher = ANY(%s)
            ORDER BY a.published_at DESC NULLS LAST, a.id DESC LIMIT 100
        """, (symbol, exchange, [PUBLISHER, WIRE, WIRE_BRIEF, SENATE, TECH, LSE, INDEX])).fetchall()
    reviewed = {(r["publisher"], r["url"]) for ticker, r in business_records() if ticker == symbol}
    prefix = re.escape(archive_prefix(symbol))
    sec_url = prefix + r"\d{18}/(?:xslFormNPORT-P_\w+/)?[\w-]+\.(?:html?|xml)"
    return frozenset(key for key, url, publisher in rows if (
        (publisher == PUBLISHER and re.fullmatch(sec_url, url))
        or (publisher in (WIRE, WIRE_BRIEF) and symbol in WIRE_NAMES and re.fullmatch(WIRE_URL, url))
        or (publisher == SENATE and symbol == "NVDA" and url in NVDA_RELEASES)
        or (publisher, url) in reviewed
    ))


def approved_articles() -> frozenset[int]:
    return frozenset(
        int(key) for key in os.getenv("PHOENIX_APPROVED_ARTICLE_IDS", "").split(",")
        if re.fullmatch(r"[1-9]\d{0,18}", key.strip()) and int(key) < 2**63
    )


def render_chat(symbol: str, exchange: str, disclosures: frozenset[int] = frozenset()) -> None:
    if "session_id" not in st.session_state:
        st.session_state.session_id = uuid4().hex
        st.session_state.conversations = {}
    history = st.session_state.conversations.setdefault((symbol, exchange), [])
    if history and isinstance(history[0], tuple):
        history[:] = [Turn(*record, evidence=None) for record in history]
    with st.container(horizontal=True, vertical_alignment="center", key="controls"):
        st.subheader("Ask Phoenix")
        if st.button("Clear chat", icon=":material/delete_sweep:"):
            history.clear()
    with st.container(height=314, border=False, autoscroll=True, key=f"history_{symbol}"):
        welcome = st.empty()
        if not history:
            welcome.html(f"""
                <div class="welcome">
                    <b>Explore {symbol}</b>
                    <p>Ask about a recent filing, compare financial terms or learn how investing works.</p>
                    <p>Try “How do I read the price chart?”</p>
                </div>
            """)
        for turn in history:
            _question(turn.question)
            _reply(turn.answer, turn.refs, getattr(turn, "method", ""))
        pending = st.container()
    suggestion = _suggestions(symbol)
    with st.container(key="composer"):
        question = (st.chat_input(f"Ask about {symbol}…",
                                  key=f"question_{symbol}") or suggestion).strip()
    st.caption("AI can make mistakes, so check the sources and keep personal financial details private.")
    if not question:
        return
    welcome.empty()
    state = PhoenixState(question=question, symbol=symbol, exchange=exchange,
                         selected_agents=[], findings=[])
    with pending, trace_request() as request:
        with span("supervisor") as routing:
            route = supervisor_node(state)
            routing["status"] = route["route_status"]
        if route["route_status"] in ("unsupported", "ignored"):
            request["status"] = route["route_status"]
            if route["route_message"]:
                st.info(route["route_message"])
            return
        other = _other_security(question, symbol)
        if other:
            st.info(f"This chat covers {symbol}. Select {other} above to research it separately.")
            return
        if not RESEARCH_LIMITS.admit(st.session_state.session_id):
            request["status"] = "rate_limited"
            st.info("Chat limit reached. Please try again later.")
            return
        approved = approved_articles() | disclosures
        if disclosures:
            state["news_ids"] = approved
        evidence = Evidence()
        resolved = follow_up(question, history, approved, evidence)
        if resolved is not None and not resolved[1]:
            st.info(resolved[0])
            return
        _question(question)
        if resolved:
            answer, refs = resolved
        elif topics := reference_topics(question):
            answer, refs = reference_answer(topics, evidence)
        elif "sentiment" in route["selected_agents"] and not MOVEMENT.search(normalized(question)):
            answer, refs = _filtered_sentiment(state, approved, evidence)
        elif MOVEMENT.search(normalized(question)) and not re.search(
            r"\b(?:earnings|revenue|dividends?|rates?|profits?|sentiment|inflation)\b", normalized(question)
        ):
            answer, refs = _movement(state, approved, evidence)
        elif route["route_status"] == "clarify" or (
            "explainer" not in route["selected_agents"]
            and re.search(r"\b(?:explain|teach me|difference between|mean|works?|in simple terms)\b",
                          normalized(question))
            and any(re.search(rf"\b{re.escape(term)}s?\b", normalized(question)) for term in DEFINITIONS)
            and not re.search(r"\b(?:latest|recent|today|yesterday|news|last|this week)\b", normalized(question))
        ):
            answer, refs = _conversation(state, history, approved, evidence)
        else:
            answer, refs = _answer(state, approved, evidence)
        method = evidence.method or ("Reference summary" if refs else "")
        remember(history, Turn(question, answer, refs, evidence if refs else Evidence(), method))
    with pending.container(key="new_reply"):
        _reply(answer, refs, method, animate=True)
