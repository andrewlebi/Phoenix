from datetime import datetime, timezone

import streamlit as st

from phoenix.tools.sentiment import ARTICLE_LIMIT, _load_articles, _summarize
from phoenix.ui.charts import timeline
from phoenix.ui.chat import approved_articles
from phoenix.ui.citations import _escape, _url


def group_news(rows: list[dict]) -> tuple[dict, list[dict]]:
    coverage, stories = _summarize(rows)
    articles = {row["article_id"]: row for row in rows}
    for story in stories:
        story["grouped"] = True
    for row in rows:
        if row["embedding"] is None:
            stories.append({"source_ids": [row["article_id"]], "grouped": False, "score": None})
    for story in stories:
        sources = []
        for key in story["source_ids"]:
            row = articles[key]
            sources.append((_escape(row["headline"]), _escape(row["publisher"]),
                            _url(dict(row, evidence_type="headline"))))
        story["links"] = sources
        story["date"] = articles[story["source_ids"][0]]["published_at"]
    stories.sort(key=lambda item: (item["date"] is not None, item["date"]), reverse=True)
    return coverage, stories


def render_news(symbol: str, exchange: str) -> None:
    st.subheader("News & coverage")
    approved = approved_articles()
    cache = st.session_state.setdefault("news_snapshots", {})
    key = (symbol, exchange)
    if key in cache and cache[key]["approved"] != approved:
        del cache[key]
    if not approved:
        st.caption("News display is awaiting source approval. Sentiment is unavailable.")
        return
    now = datetime.now(timezone.utc)
    if key not in cache or (now - cache[key]["attempt"]).total_seconds() >= 300:
        entry = cache.setdefault(key, {"approved": approved})
        entry["attempt"] = now
        try:
            rows = _load_articles(symbol, exchange, approved)
            entry["report"] = group_news([r for r in rows if r["article_id"] in approved])
            entry["checked"] = now
        except Exception:
            entry["failed"] = True
        else:
            entry["failed"] = False
    entry = cache[key]
    if "report" not in entry:
        st.warning("News unavailable. Phoenix will retry on a later visit.")
        return
    if entry["failed"]:
        st.warning("Refresh failed. Showing the last saved results.")
    coverage, items = entry["report"]
    st.caption(f"Database checked {entry['checked']:%b %d, %Y · %H:%M} UTC · Up to {ARTICLE_LIMIT} approved articles")
    if not items:
        st.caption(f"No approved articles found for {symbol}.")
        return
    score = coverage["sentiment_score"]
    st.write(f"**{coverage['article_count']}** articles · **{coverage['story_count']}** grouped stories "
             f"· **{coverage['publisher_count']}** publishers")
    if score is not None:
        st.caption(f"Average news tone {score:+.2f} across {coverage['scored_stories']} scored stories. "
                   "Each story counts once. Scores range from −1 to +1.")
    else:
        st.caption("No scored stories available.")
    dated = [item for item in items if item["grouped"] and item["date"]]
    if dated:
        st.plotly_chart(timeline(dated), width="stretch", config={"displayModeBar": False})
        st.caption("Stories by first publication day (UTC). Dots show average headline tone.")
    st.subheader("Recent developments")
    dates = sorted({i["date"].astimezone(timezone.utc).date().isoformat() for i in items if i["date"]},
                   reverse=True)
    if dates:
        day = st.selectbox("Publication day (UTC)", ["All dates", *dates], key=f"day_{symbol}")
        if day != "All dates":
            items = [i for i in items if i["date"] and i["date"].astimezone(timezone.utc).date().isoformat() == day]
    with st.container(height=370, border=False):
        for item in items:
            date = item["date"]
            stamp = date.astimezone(timezone.utc).strftime("%b %d, %Y · %H:%M UTC") if date else "Date unavailable"
            tone = "Unscored" if item["grouped"] else "Ungrouped"
            if item["score"] is not None:
                tone = f"Tone {item['score']:+.2f}"
            st.caption(f"{stamp} · {tone}")
            for title, publisher, url in item["links"]:
                st.markdown(f"[{title}]({url}) · {publisher}")
            st.divider()
