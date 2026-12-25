import json
from datetime import date, datetime, timezone
from xml.etree import ElementTree

import httpx
import streamlit as st

from phoenix.ingestion.business import LSE_CREDIT, LSE_URL, business_records
from phoenix.ingestion.feeds import FED_FEED, FED_SCORES, parse_releases
from phoenix.ingestion.sec import COMPANY_CIKS
from phoenix.tools.events import search_sec_filings
from phoenix.ui.citations import _escape, _url


TECH_TAGS = {"NVDA": "nvidia", "MSFT": "microsoft", "AAPL": "apple"}
FORMS = {"8-K": "Current report", "10-Q": "Quarterly report", "10-K": "Annual report"}


@st.cache_data(ttl=900, max_entries=16, show_spinner=False)
def load_updates(source: str) -> tuple[datetime, list[tuple[date, str, str]] | None]:
    now = datetime.now(timezone.utc)
    try:
        tech = source.startswith("tc:")
        wire = source.startswith("wire:") and source[5:] in COMPANY_CIKS
        if source == "Fed" or tech or wire:
            url = FED_FEED
            if tech:
                url = f"https://techcrunch.com/tag/{TECH_TAGS[source[3:]]}/feed/"
            elif wire:
                url = f"https://capitaldatawire.com/feeds/asset/{source[5:]}.rss"
            response = httpx.get(url, timeout=6)
            response.raise_for_status()
            return now, parse_releases(response.content, tech=tech, wire=wire)
        report = search_sec_filings(source)
        if report["status"] in ("success", "no_results"):
            return now, [
                (date.fromisoformat(row["filing_date"]), FORMS[row["form"]] + " · " + row["form"], _url(row))
                for row in report["sources"]
            ]
    except (httpx.HTTPError, ElementTree.ParseError, KeyError, TypeError, ValueError):
        pass
    return now, None


def fed_scores() -> dict:
    try:
        data = json.loads(FED_SCORES.read_text(encoding="utf-8"))
        if data["model"] == "ProsusAI/finbert":
            return {(row["url"], row["title"]): row["score"] for row in data["releases"]}
    except (OSError, KeyError, ValueError, TypeError):
        pass
    return {}


def _feed(source: str) -> None:
    key = f"updates_{source}"
    with st.spinner("Checking updates…"):
        checked, entries = load_updates(source)
    if entries is None:
        st.caption("Refresh unavailable. " + ("Showing saved updates." if key in st.session_state else ""))
        if key not in st.session_state:
            return
        checked, entries = st.session_state[key]
    else:
        st.session_state[key] = checked, entries
    note = ""
    if source.startswith("wire:"):
        note = "AI-written coverage · Only processed ticker matches enter sentiment · "
    elif source.startswith("tc:"):
        note = "Display only · "
    st.caption(f"{note}Checked {checked:%b %d, %Y · %H:%M} UTC")
    if not entries:
        st.caption("No matching reports found.")
    for day, title, url in entries:
        credit = " · TechCrunch" if source.startswith("tc:") else ""
        if source.startswith("wire:"):
            credit = " · Capital Data Wire"
        st.markdown(f"**{day:%b %d, %Y}**{credit}  ·  [{_escape(title)}]({url})")


def render_fed_tone() -> None:
    if "updates_Fed" not in st.session_state:
        return
    checked, entries = st.session_state["updates_Fed"]
    scores = fed_scores()
    matches = [(day, title, url) for day, title, url in entries if (url, title) in scores]
    if matches:
        with st.expander("Market context · Federal Reserve headline tone"):
            st.caption(f"Excluded from the ticker score · Checked {checked:%b %d, %H:%M} UTC")
            for day, title, url in matches:
                st.markdown(f"**{day:%b %d, %Y}** · [{_escape(title)}]({url}) · Tone {scores[url, title]:+.2f}")


def render_updates(symbol: str) -> None:
    if symbol in COMPANY_CIKS:
        labels = [f"{symbol} · SEC filings", "Capital Data Wire", "Federal Reserve"]
        if symbol in TECH_TAGS:
            labels.insert(0, "TechCrunch")
        *publisher, filings, wire, macro, archive = st.tabs([*labels, "Business archive"])
        with archive:
            articles = [r for ticker, r in business_records() if ticker == symbol]
            st.caption("Selected business reporting and analysis · Phoenix writes the Techdirt briefs.")
            for row in sorted(articles, key=lambda r: r["published_at"], reverse=True):
                credit = LSE_CREDIT if row["url"] == LSE_URL else ""
                st.markdown(f"**{row['published_at']:%b %d, %Y}** · {row['publisher']} · "
                            f"[{_escape(row['headline'])}]({row['url']}) {credit}")
        if publisher:
            with publisher[0]:
                _feed(f"tc:{symbol}")
        with filings:
            _feed(symbol)
        with wire:
            _feed(f"wire:{symbol}")
        with macro:
            _feed("Fed")
    else:
        st.markdown("**Index updates · Selected announcements**")
        for ticker, row in business_records():
            if ticker == symbol:
                st.markdown(f"**{row['published_at']:%b %d, %Y}** · [{_escape(row['headline'])}]({row['url']})")
        st.caption("Index membership changes provide context for the fund. They do not measure fund returns.")
        st.markdown("**Federal Reserve · Market-wide news**")
        _feed("Fed")
