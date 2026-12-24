import streamlit as st

from phoenix.ui.charts import price_chart
from phoenix.ui.chat import SECURITIES, render_chat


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
        with market, st.container(border=True):
            st.subheader("Price chart")
            price_chart(symbol)
        with research, st.container(border=True, key="research"):
            st.subheader("Ask Phoenix")
            render_chat(symbol, exchange)
