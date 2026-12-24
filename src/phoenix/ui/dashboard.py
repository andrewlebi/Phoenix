from datetime import date, datetime, timezone

import streamlit as st

from phoenix.tools.glossary import DEFINITIONS
from phoenix.ui.charts import price_chart
from phoenix.ui.chat import SECURITIES, render_chat
from phoenix.ui.news import render_news


FED_CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"


def next_meeting(today: date) -> date | None:
    for month, day in ((1, 26), (3, 16), (4, 27), (6, 8), (7, 27), (9, 14), (10, 26)):
        start = date(2027, month, day)
        if start >= today:
            return start
    return None


def _education() -> None:
    with st.container(border=True):
        st.subheader("Market calendar")
        meeting = next_meeting(datetime.now(timezone.utc).date())
        if meeting:
            st.markdown(f"**{meeting:%b %d}–{meeting.day + 1}, {meeting.year}** · Federal Reserve meeting")
            st.caption("The Fed reviews interest rates, which can affect borrowing costs across the market. "
                       "Dates may change.")
        st.markdown(f"[Check the Federal Reserve calendar ↗]({FED_CALENDAR})")
    with st.container(border=True):
        st.subheader("Financial glossary")
        terms = sorted(DEFINITIONS)
        term = st.selectbox("Choose a term", terms, index=terms.index("news sentiment score"),
                            placeholder="Search financial terms", label_visibility="collapsed",
                            format_func=lambda s: s.upper() if s in ("etf", "10-q", "10-k", "8-k")
                            else s.capitalize().replace("Sec filing", "SEC filing"))
        st.write(DEFINITIONS[term])


def _header() -> tuple[str, str]:
    left, right = st.columns([3, 2], vertical_alignment="center")
    left.html('<div class="brand">Phoenix</div>')
    symbol = right.selectbox(
        "Search company or ticker", list(SECURITIES), key="selected_symbol",
        format_func=lambda key: f"{key}  ·  {SECURITIES[key][0]}",
        icon=":material/search:", label_visibility="collapsed",
    )
    return symbol, SECURITIES[symbol][1]


def render_dashboard() -> None:
    symbol, exchange = _header()
    name = SECURITIES[symbol][0]
    st.html(f"""
        <section class="intro">
            <div class="identity"><strong>{symbol}</strong> {exchange}</div>
            <h1>{name}</h1>
        </section>
    """)
    with st.container(key="dashboard"):
        market, research = st.columns([3, 2], gap="medium")
        with market:
            with st.container(border=True):
                st.subheader("Price chart")
                price_chart(symbol)
            with st.container(border=True):
                render_news(symbol, exchange)
        with research:
            with st.container(border=True, key="research"):
                st.subheader("Ask Phoenix")
                render_chat(symbol, exchange)
            _education()
