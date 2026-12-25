import os
from base64 import b64encode
from datetime import date, datetime, timezone

import psycopg

import streamlit as st

from phoenix.ui.charts import price_chart
from phoenix.ui.chat import ISSUERS, SECURITIES, disclosure_ids, render_chat
from phoenix.ui.news import render_news, render_sentiment


FED_CALENDAR = "https://www.federalreserve.gov/monetarypolicy/fomccalendars.htm"
BRANDS = {
    "NVDA": ("M5 5H19V19H5Z M9 9H15V15H9Z M9 2V5 M15 2V5 M9 19V22 M15 19V22 M2 9H5 M2 15H5 M19 9H22 M19 15H22", "#a6db54", "#426e11"),
    "JPM": ("M2 9L12 3L22 9Z M6 12V18 M12 12V18 M18 12V18 M3 21H21", "#e3b58d", "#78472d"),
    "AAPL": ("M7 2H17Q19 2 19 4V20Q19 22 17 22H7Q5 22 5 20V4Q5 2 7 2Z M10 5H14 M11 19H13", "#d7e2ef", "#52647a"),
    "MSFT": ("M6 18A5 5 0 0 1 5 8A7 7 0 0 1 18 10A4 4 0 0 1 18 18Z M10 11L8 13L10 15 M14 11L16 13L14 15", "#75caff", "#125ea0"),
    "SPY": ("M2 7L12 2L22 7L12 12Z M2 12L12 17L22 12 M2 17L12 22L22 17", "#70e0cd", "#116962"),
    "QQQ": ("M4 20V13H8V20Z M10 20V8H14V20Z M16 20V3H20V20Z", "#bbaaff", "#4d3999"),
}


def next_meeting(today: date) -> date | None:
    for month, day in ((1, 26), (3, 16), (4, 27), (6, 8), (7, 27), (9, 14), (10, 26)):
        start = date(2027, month, day)
        if start >= today:
            return start
    return None


EARNINGS = {
    "JPM": (date(2027, 1, 14), "8:30 AM ET",
            "https://www.jpmorganchase.com/ir/news/2026/jpmc-to-host-fourth-quarter-and-full-year-2026-earnings-call"),
}


def _calendar(symbol: str) -> None:
    today = datetime.now(timezone.utc).date()
    with st.container(border=True, key="calendar"):
        st.subheader("Market calendar")
        event = EARNINGS.get(symbol)
        if event and event[0] >= today:
            day, time, url = event
            st.markdown(f"**{day:%b %d, %Y}** · [{symbol} earnings call ↗]({url}) · {time}")
        elif symbol not in ("SPY", "QQQ"):
            st.markdown(f"**{symbol} earnings** · Date unconfirmed · [Issuer updates ↗]({ISSUERS[symbol][1]})")
        meeting = next_meeting(today)
        if meeting:
            st.markdown(f"**{meeting:%b %d}–{meeting.day + 1}, {meeting.year}** · [Federal Reserve meeting ↗]({FED_CALENDAR})")
            st.caption("The Fed reviews interest rates, which can affect borrowing costs across the market. "
                       "Dates may change.")
        else:
            st.markdown(f"[Federal Reserve calendar ↗]({FED_CALENDAR})")


def _header() -> tuple[str, str]:
    symbol = st.selectbox(
        "Search company or ticker", list(SECURITIES), key="selected_symbol",
        format_func=lambda key: f"{key}  ·  {SECURITIES[key][0]}",
        icon=":material/search:", label_visibility="collapsed", width=480,
    )
    return symbol, SECURITIES[symbol][1]


def _approved(symbol: str, exchange: str) -> frozenset[int] | None:
    try:
        return disclosure_ids(symbol, exchange, os.getenv("PHOENIX_DATABASE", "local"))
    except (psycopg.Error, OSError, KeyError, ValueError):
        return None


@st.fragment(run_every=300)
def _tone(symbol: str, exchange: str) -> None:
    render_sentiment(symbol, exchange, _approved(symbol, exchange))


def render_dashboard() -> None:
    symbol, exchange = _header()
    name = SECURITIES[symbol][0]
    mark, accent, shade = BRANDS[symbol]
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" fill="none" '
           f'stroke="#10141b" stroke-width="1.7" stroke-linecap="round" stroke-linejoin="round">'
           f'<path d="{mark}"/></svg>')
    icon = b64encode(svg.encode()).decode()
    st.html(f"<style>.st-key-dashboard {{--accent:{accent};--shade:{shade}}}</style>")
    st.container(key=f"security_{symbol}").html(f"""
        <section class="intro" style="--accent:{accent};--shade:{shade}">
            <span class="company-mark" aria-hidden="true">
                <img src="data:image/svg+xml;base64,{icon}" alt="" width="58%">
            </span>
            <div>
                <div class="identity"><strong>{symbol}</strong> {exchange}</div>
                <h1>{name}</h1>
            </div>
        </section>
    """)
    with st.container(key="dashboard"):
        market, research = st.columns([3, 2], gap="medium")
        with market:
            with st.container(border=True, key="price"):
                st.subheader("Price chart")
                price_chart(symbol)
            _calendar(symbol)
        with market.container(border=True, key="coverage"):
            render_news(symbol)
        ids = _approved(symbol, exchange)
        with research:
            with st.container(border=True, key="research"):
                render_chat(symbol, exchange, ids or frozenset())
        with research.container(border=True, key="sentiment"):
            _tone(symbol, exchange)
