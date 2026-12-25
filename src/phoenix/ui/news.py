import re
from collections import Counter
from datetime import datetime, timedelta, timezone
from functools import partial

import streamlit as st

from phoenix.ingestion.business import INDEX, TECH, LSE, LSE_CREDIT, LSE_URL
from phoenix.ingestion.disclosures import PUBLISHER
from phoenix.ingestion.feeds import WIRE, WIRE_BRIEF
from phoenix.ingestion.senate import SENATE
from phoenix.tools.sentiment import RECENT_LIMIT, _load_articles, _summarize, score_text, tone_label
from phoenix.ui.charts import TONE_COLORS, timeline
from phoenix.ui.chat import approved_articles, issuer_links
from phoenix.ui.citations import _escape, _url
from phoenix.ui.updates import render_updates, render_fed_tone


def _topic(title: str) -> str:
    for pattern, label in (
        (r"nasdaq-100|s&p 500", "Index changes"),
        (r"layoffs|job cuts|cuts jobs|cuts xbox jobs", "Workforce"),
        (r"xbox|dlss|apple watch|software flaws", "Products & services"),
        (r"senate|export controls|chip diversion", "Regulatory oversight"),
        (r"13f|holdings|institutional|positions", "Institutional holdings"),
        (r"compensation|pay package", "Compensation"),
        (r"shareholder vote|voting results", "Governance"),
        (r"quarterly report|annual report|results|earnings", "Financial reporting"),
        (r"appoints?|resigns?|steps down|director|ceo|cfo|leadership", "Leadership"),
        (r"portfolio holdings|prospectus|shareholder report|net asset value|nav", "Fund reporting"),
        (r"acquisition|acquire[sd]?|merger", "M&A"),
        (r"dividend|repurchase|buyback", "Capital returns"),
        (r"debt|notes|bond[s]?", "Financing"),
    ):
        if re.search(rf"\b(?:{pattern})\b", title, re.I):
            return label
    return "Other updates"


def group_news(rows: list[dict]) -> tuple[dict, list[dict]]:
    coverage, stories = _summarize(rows)
    articles = {row["article_id"]: row for row in rows}
    for story in stories:
        story["grouped"] = True
    for row in rows:
        if row["embedding"] is None:
            stories.append({"source_ids": [row["article_id"]], "headline": row["headline"],
                            "grouped": False, "score": None})
    for story in stories:
        sources = []
        story["publishers"] = [articles[key]["publisher"] for key in story["source_ids"]
                               if articles[key]["score"] is not None and story["grouped"]]
        story["notice"] = all(
            articles[key]["publisher"] == PUBLISHER and " files " in articles[key]["headline"]
            for key in story["source_ids"]
        )
        for key in story["source_ids"]:
            row = articles[key]
            sources.append((_escape(row["headline"]), _escape(row["publisher"]),
                            _url(dict(row, evidence_type="headline"))))
        story["links"] = sources
        story["date"] = articles[story["source_ids"][0]]["published_at"]
    stories.sort(key=lambda item: (item["date"] is not None, item["date"]), reverse=True)
    return coverage, stories


@st.fragment(run_every=900, parallel=True)
def render_news(symbol: str) -> None:
    st.subheader("News & filings")
    st.markdown(issuer_links(symbol))
    render_updates(symbol)
    render_fed_tone()


def render_sentiment(symbol: str, exchange: str, disclosures: frozenset[int] | None) -> None:
    st.subheader(f"{symbol} · Headline sentiment")
    approved = approved_articles() | (disclosures or frozenset())
    if disclosures is None:
        st.warning("The research database is offline. Stored headlines are unavailable.")
    cache = st.session_state.setdefault("news_snapshots", {})
    key = (symbol, exchange)
    if key in cache and cache[key]["approved"] != approved:
        del cache[key]
    if not approved:
        if disclosures is not None:
            st.caption(f"No approved headlines are available for {symbol} yet.")
        return
    now = datetime.now(timezone.utc)
    if key not in cache or (now - cache[key]["attempt"]).total_seconds() >= 300:
        entry = cache.setdefault(key, {"approved": approved})
        entry["attempt"] = now
        try:
            rows = _load_articles(symbol, exchange, approved)
            entry["rows"] = [r for r in rows if r["article_id"] in approved][:RECENT_LIMIT]
            entry["checked"] = now
        except Exception:
            entry["failed"] = True
        else:
            entry["failed"] = False
    entry = cache[key]
    if "rows" not in entry:
        st.warning("Sentiment unavailable. Phoenix will retry on a later visit.")
        return
    if entry["failed"]:
        st.warning("Refresh failed. Showing the last saved results.")
    rows = entry["rows"]
    entry["sample"] = []
    entry["scope"] = "Combined · All"
    groups = {PUBLISHER: "SEC filings", SENATE: "Senate", INDEX: "Index updates", WIRE: "Publishers",
              WIRE_BRIEF: "Publishers", TECH: "Publishers", LSE: "Publishers"}
    options = sorted({groups.get(row["publisher"], "Other") for row in rows})
    if not rows:
        st.caption(f"No approved articles found for {symbol}.")
        return
    selected = "Combined"
    if len(options) > 1:
        selected = st.segmented_control("Sentiment sources", ["Combined", *options],
                                        default="Combined", required=True, width="stretch",
                                        label_visibility="collapsed", key=f"sources_{symbol}")
        if selected != "Combined":
            rows = [r for r in rows if groups.get(r["publisher"], "Other") == selected]
    periods = {"1W": 7, "1M": 30, "3M": 90, "6M": 180, "1Y": 365, "All": None}
    period = st.segmented_control("Sentiment period", list(periods), default="1M", required=True,
                                  label_visibility="collapsed", key=f"period_{symbol}", width="stretch")
    today = now.date()
    days = periods[period]
    start = today - timedelta(days=days - 1) if days else None
    newest = max((r["published_at"].astimezone(timezone.utc).date()
                  for r in rows if r["published_at"]), default=None)
    if start:
        rows = [r for r in rows if r["published_at"] and
                start <= r["published_at"].astimezone(timezone.utc).date() <= today]
    scope = f"{symbol}_{selected}_{period}"
    entry["sample"] = rows
    entry["scope"] = f"{selected} · {period}"
    if st.session_state.get("story_scope") != scope:
        st.session_state["story_scope"] = scope
        _filter_day(symbol, "All dates")
    if not rows:
        latest = f" Latest headline {newest:%b %d, %Y}." if newest else ""
        st.caption(f"No headlines in this period.{latest} Select All to see the full sample.")
        return
    coverage, items = group_news(rows)
    score = coverage["sentiment_score"]
    if score is not None:
        label = tone_label(score)
        count = coverage["story_count"]
        scored = coverage["scored_stories"]
        total = coverage["article_count"]
        summary = f"{count} stories" if count != 1 else "1 story"
        if scored != count:
            summary = f"{scored} of {summary} scored"
        st.html(f'<div class="tone-summary" style="--tone:{TONE_COLORS[label]}">'
                f'<strong>{score_text(score)}</strong><b>{label}</b>'
                f'<span>{summary} · {total} headline{"s" if total != 1 else ""}</span></div>')
    else:
        st.caption("No scored stories available.")
    if newest:
        age = (today - newest).days
        freshness = "today" if age == 0 else "yesterday" if age == 1 else f"{age} days ago"
        warning = "**Historical sample** · " if age >= 3 else ""
        st.caption(f"{warning}Latest headline {freshness}")
    dated = [i for i in items if i["grouped"] and i["date"]]
    chart_key = f"chart_{scope}"
    if any(i["score"] is not None for i in dated):
        chart = timeline(dated, start, today)
        st.plotly_chart(chart, width="stretch", theme=None, key=chart_key,
                        config={"displayModeBar": False}, selection_mode="points",
                        on_select=partial(_select_day, symbol, chart_key, tuple(chart.data[0].x)))
        if len({i["date"].date() for i in dated if i["score"] is not None}) == 1 and start:
            st.caption("One scored day. Try a wider range for more context.")
        else:
            st.caption("Daily average · Select a point to see its stories")
    with st.expander("Sources & methodology"):
        st.caption("[FinBERT](https://huggingface.co/ProsusAI/finbert) measures headline wording. "
                   "Each story counts once. Investor sentiment may differ. Neutral within ±0.05.")
        st.caption(f"All includes up to {RECENT_LIMIT} recent approved headlines. "
                   "New sentiment answers use the selected source and time range.")
        if start:
            st.caption(f"{start:%b %d, %Y} – {today:%b %d, %Y} UTC · {days} days")
        st.caption(f"Checked {entry['checked']:%b %d, %H:%M} UTC · Checks stored scores every 5 minutes. "
                   "New headlines are scored during manual imports.")
        _sources(rows, items, symbol)
    chosen = st.session_state.get(f"day_{symbol}", "All dates")
    expanded = any(i["date"] and i["date"].astimezone(timezone.utc).date().isoformat() == chosen
                   for i in items)
    with st.expander("Stories in this sample", expanded=expanded,
                     key=f"stories_{scope}_{chosen}"):
        _stories(items, symbol)


def _select_day(symbol: str, chart_key: str, dates: tuple) -> None:
    points = st.session_state[chart_key]["selection"]["points"]
    index = points[-1].get("point_index") if points else None
    valid = isinstance(index, int) and 0 <= index < len(dates)
    _filter_day(symbol, dates[index].isoformat() if valid else "All dates")


def _filter_day(symbol: str, day: str) -> None:
    st.session_state[f"day_{symbol}"] = day
    st.session_state[f"tone_{symbol}"] = "All tones"
    st.session_state[f"category_{symbol}"] = "All categories"


def _sources(rows: list[dict], items: list[dict], symbol: str) -> None:
    labels = {PUBLISHER: "SEC briefs", SENATE: "Senate briefs", WIRE_BRIEF: WIRE, TECH: "Techdirt briefs"}
    counts = Counter(labels.get(p, p) for item in items for p in item["publishers"])
    if counts:
        breakdown = " · ".join(f"{_escape(source)} ({n})" for source, n in counts.most_common())
        st.caption(f"Scored headlines · {breakdown}. Switching news tabs leaves the score unchanged.")
    if any(r["publisher"] in (TECH, WIRE_BRIEF) for r in rows):
        st.caption("Phoenix briefs score our wording of reported events. Publisher coverage includes analysis.")
    if any(r["url"] == LSE_URL for r in rows):
        st.caption(f"[LSE Business Review analysis]({LSE_URL}) · {LSE_CREDIT}")
    if symbol == "JPM" and any("preferred" in r["headline"].lower() for r in rows):
        st.caption("Includes preferred shares, which can trade differently from JPM common stock.")
    notices = sum(item["notice"] and item["score"] is not None for item in items)
    if notices:
        events = [item["score"] for item in items if not item["notice"] and item["score"] is not None]
        if events:
            st.caption(f"Excluding {notices} routine filing notices, {len(events)} event briefs "
                       f"average {sum(events) / len(events):+.2f}.")
        else:
            st.caption("Only routine filing notices are scored. There is no event-specific sample yet.")


def _stories(items: list[dict], symbol: str) -> None:
    dates = sorted({i["date"].astimezone(timezone.utc).date().isoformat() for i in items if i["date"]},
                   reverse=True)
    if st.session_state.get(f"day_{symbol}") not in dates:
        st.session_state[f"day_{symbol}"] = "All dates"
    with st.container(horizontal=True, gap="small", key="story_filters"):
        day = st.selectbox("Publication day (UTC)", ["All dates", *dates], key=f"day_{symbol}", width=210)
        sentiment = st.selectbox("Sentiment", ["All tones", *TONE_COLORS, "Unscored"],
                                 key=f"tone_{symbol}", width=185)
        categories = sorted({_topic(i["headline"]) for i in items})
        if st.session_state.get(f"category_{symbol}") not in categories:
            st.session_state[f"category_{symbol}"] = "All categories"
        category = st.selectbox("Event category", ["All categories", *categories],
                                key=f"category_{symbol}", width=235)
    if day != "All dates":
        items = [i for i in items if i["date"] and i["date"].astimezone(timezone.utc).date().isoformat() == day]
    if sentiment != "All tones":
        items = [i for i in items if (tone_label(i["score"]) if i["score"] is not None else "Unscored") == sentiment]
    if category != "All categories":
        items = [i for i in items if _topic(i["headline"]) == category]
    if not items:
        st.caption("No stories match these filters.")
        return
    with st.container(key="story_feed", height=370, border=False, gap="small"):
        for item in items:
            date = item["date"]
            stamp = date.astimezone(timezone.utc).strftime("%b %d, %Y · %H:%M UTC") if date else "Date unavailable"
            tone = "Unscored" if item["grouped"] else "Ungrouped"
            color = "#bdc6d3"
            if item["score"] is not None:
                label = tone_label(item["score"])
                color = TONE_COLORS[label]
                tone = f"{label} {score_text(item['score'])}"
            with st.container(key=f"brief_{item['source_ids'][0]}", gap=None):
                st.html(f'<div class="brief-meta"><b style="color:{color};background:{color}16">'
                        f'{tone}</b><span>{_topic(item["headline"])}</span>{stamp}</div>')
                for title, publisher, url in item["links"]:
                    st.markdown(f"[{title}]({url}) · {publisher}")
                    if url == LSE_URL:
                        st.caption(LSE_CREDIT)
