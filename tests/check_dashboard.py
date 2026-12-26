import os
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from phoenix.ui.charts import timeline
from phoenix.ingestion.business import TECH, business_records
from phoenix.ingestion.disclosures import PUBLISHER
from phoenix.ui.dashboard import next_meeting
from phoenix.tools.sentiment import score_text
from phoenix.ui.news import _select_day, group_news
from phoenix.ui.updates import parse_releases


APP = Path(__file__).resolve().parents[1] / "app.py"


def article(key, score, embedding):
    return dict(article_id=key, headline=f"Example {key}", publisher="Test",
                url=f"https://example.org/{key}", score=score, embedding=embedding,
                published_at=datetime.now(timezone.utc) - timedelta(days=1))


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("phoenix.ui.dashboard.disclosure_ids", return_value=frozenset()))
        self.updates = self.enterContext(patch("phoenix.ui.updates.load_updates",
                                               return_value=(datetime.now(timezone.utc), [])))
        self.enterContext(patch.dict(os.environ, {
            "PHOENIX_MODE": "public", "PHOENIX_APPROVED_ARTICLE_IDS": "1,2,3",
            "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
        }))
        self.load = self.enterContext(patch("phoenix.ui.news._load_articles"))
        self.load.return_value = [article(1, .8, np.array([1., 0.])),
                                  article(2, .4, np.array([1., 0.])),
                                  article(3, -.6, np.array([0., 1.]))]

    def test_source_filter_recalculates_before_clustering(self):
        self.load.return_value[0]["publisher"] = TECH
        for row in self.load.return_value[1:]:
            row["publisher"] = PUBLISHER
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        page.segmented_control(key="sources_NVDA").set_value("Publishers").run()
        self.assertFalse(page.exception)
        self.assertTrue(any("+0.80" in h.proto.body for h in page.get("html")))
        self.load.assert_called_once()

    def test_chart_selection_resets_conflicting_filters(self):
        session = {"chart": {"selection": {"points": [{"point_index": 1}]}},
                   "tone_NVDA": "Positive", "category_NVDA": "Leadership"}
        with patch("phoenix.ui.news.st.session_state", session):
            _select_day("NVDA", "chart", (date(2026, 11, 26), date(2026, 12, 9)))
            self.assertEqual(session["day_NVDA"], "2026-12-09")
            self.assertEqual(session["tone_NVDA"], "All tones")
            self.assertEqual(session["category_NVDA"], "All categories")
            session["chart"]["selection"]["points"].clear()
            _select_day("NVDA", "chart", ())
            self.assertEqual(session["day_NVDA"], "All dates")

    def test_score_does_not_round_into_neutral_band(self):
        self.assertEqual(score_text(-.052), "-0.052")
        self.assertEqual(score_text(.05), "+0.05")
        self.assertEqual(score_text(-.001), "+0.00")

    def test_chat_uses_displayed_source_and_period_without_refetching(self):
        self.load.return_value[0].update(publisher=TECH, score=-.051,
                                         published_at=datetime.now(timezone.utc) - timedelta(days=10))
        with patch("phoenix.tools.sentiment._load_articles") as reload, patch("phoenix.ui.chat.sleep"):
            page = AppTest.from_file(str(APP), default_timeout=20).run()
            page.segmented_control(key="sources_NVDA").set_value("Publishers").run()
            page.button(key="suggest_News sentiment").click().run()
            self.assertFalse(page.exception)
            reply = page.chat_message[-1].markdown[0].value
            self.assertIn("-0.051", reply)
            self.assertIn("example.org/1", reply)
            self.assertNotIn("example.org/2", reply)
            page.segmented_control(key="period_NVDA").set_value("1W").run()
            page.button(key="suggest_News sentiment").click().run()
            self.assertFalse(page.exception)
            self.assertIn("No scored stories", page.chat_message[-1].markdown[0].value)
            reload.assert_not_called()

    def test_period_changes_score_and_handles_empty_week(self):
        now = datetime.now(timezone.utc)
        for row, age in zip(self.load.return_value, [29, 30, 65], strict=True):
            row["published_at"] = now - timedelta(days=age)
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        period = "period_NVDA"
        self.assertEqual(page.segmented_control(key=period).value, "1M")
        self.assertTrue(any("1 story · 1 headline" in h.proto.body for h in page.get("html")))
        page.segmented_control(key=period).set_value("1W").run()
        self.assertFalse(page.get("plotly_chart"))
        self.assertTrue(any("No headlines in this period" in c.value for c in page.caption))
        page.segmented_control(key=period).set_value("All").run()
        self.assertFalse(page.exception)
        self.assertTrue(any("3 headlines" in h.proto.body for h in page.get("html")))
        self.assertEqual(len(page.get("plotly_chart")), 1)
        self.load.assert_called_once()

    def test_full_sample_sentiment_stays_local(self):
        rows = [article(i, .4, np.array([1., 0.])) for i in range(1, 32)]
        self.load.return_value = rows
        with patch("phoenix.ui.dashboard.disclosure_ids", return_value=frozenset(range(1, 32))), \
             patch("phoenix.tools.sentiment._load_articles", return_value=rows), \
             patch("phoenix.prompts.generate_response") as model, patch("phoenix.ui.chat.sleep"):
            page = AppTest.from_file(str(APP), default_timeout=20).run()
            page.button(key="suggest_News sentiment").click().run()
            self.assertFalse(page.exception)
            text = page.chat_message[-1].markdown[0].value
            self.assertIn("example.org/30", text)
            self.assertNotIn("example.org/15", text)
            self.assertIn("example.org/15", page.chat_message[-1].expander[-1].markdown[0].value)
            self.assertNotIn("example.org/31", text)
            model.assert_not_called()

    def test_stale_headlines_cannot_explain_a_move(self):
        for row in self.load.return_value:
            row["published_at"] = datetime.now(timezone.utc) - timedelta(days=10)
        with patch("phoenix.ui.chat.sleep"), patch("phoenix.ui.chat._research") as research:
            page = AppTest.from_file(str(APP), default_timeout=20).run()
            self.assertTrue(any("Historical sample" in c.value for c in page.caption))
            page.chat_input[0].set_value("Why is NVDA down today?").run()
            text = page.chat_message[-1].markdown[0].value
            self.assertIn("can’t verify", text)
            self.assertNotIn("Example", text)
            research.assert_not_called()

    def test_etfs_have_index_updates(self):
        for ticker in ("QQQ", "SPY"):
            self.assertTrue(any(s == ticker and ticker in r["headline"] for s, r in business_records()))

    def test_reviewed_articles_have_unique_links_and_aware_dates(self):
        rows = business_records()
        self.assertEqual(len(rows), len({(s, r["url"]) for s, r in rows}))
        for symbol, row in rows:
            self.assertIsNotNone(row["published_at"].utcoffset())
            self.assertTrue(row["url"].startswith("https://"))

    def test_daily_tone_weights_stories_equally(self):
        coverage, stories = group_news(self.load.return_value)
        self.assertEqual(coverage["story_count"], 2)
        chart = timeline(stories)
        self.assertEqual(len(chart.data), 1)
        line = chart.data[0]
        self.assertEqual(line.mode, "lines+markers")
        self.assertEqual(line.fill, "tozeroy")
        self.assertTrue(chart.layout.xaxis.automargin)
        self.assertTrue(chart.layout.yaxis.automargin)
        self.assertAlmostEqual(line.y[0], 0.)
        self.assertEqual(list(line.customdata[0][:2]), [2, 2])
        self.assertIn("Example", line.customdata[0][2])
        self.assertEqual(list(chart.layout.yaxis.tickvals), [-1, -.5, 0, .5, 1])

    def test_no_score_without_evidence(self):
        rows = [article(1, .5, None), article(2, None, np.ones(2))]
        coverage, stories = group_news(rows)
        self.assertEqual(len(stories), 2)
        self.assertIsNone(coverage["sentiment_score"])
        self.assertEqual(coverage["ungrouped_articles"], 1)

    def test_model_category_controls_card_and_filter(self):
        from phoenix.models.events import MODEL

        self.load.return_value[2].update(headline="Acme expands overnight",
                                         event_model=MODEL, event_label="deals_partnerships",
                                         event_confidence=.8)
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        page.selectbox(key="category_NVDA").select("Deals & partnerships").run()
        self.assertFalse(page.exception)
        self.assertTrue(any("DeBERTa" in h.proto.body for h in page.get("html")))
        self.assertTrue(any("Acme expands" in m.value for m in page.markdown))
        self.assertFalse(any("Example 1" in m.value for m in page.markdown))

    def test_filters_combine_and_reset_by_ticker(self):
        self.load.return_value[2]["headline"] = "Acme raises dividend"
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        page.selectbox(key="category_NVDA").select("Capital actions").run()
        self.assertTrue(any("raises dividend" in m.value for m in page.markdown))
        self.assertFalse(any("Example 1" in m.value for m in page.markdown))
        page.selectbox(key="tone_NVDA").select("Positive").run()
        self.assertTrue(any("No stories match" in c.value for c in page.caption))
        page.selectbox(key="selected_symbol").select("MSFT").run()
        self.assertEqual(page.selectbox(key="tone_MSFT").value, "All tones")
        self.assertFalse(page.exception)

    def test_wire_rejects_external_urls(self):
        item = b"""<item><title>Update</title><link>https://capitaldatawire.com/stories/example</link>
        <pubDate>Mon, 21 Dec 2026 12:00:00 GMT</pubDate></item>"""
        data = b"<rss><channel>" + item + b"</channel></rss>"
        self.assertEqual(len(parse_releases(data, wire=True)), 1)
        with self.assertRaises(ValueError):
            parse_releases(data.replace(b"capitaldatawire.com", b"example.org"), wire=True)

    def test_fed_score_requires_matching_title_and_url(self):
        now = datetime.now(timezone.utc)
        url = "https://www.federalreserve.gov/newsevents/pressreleases/example.htm"
        self.updates.side_effect = lambda key: (now, [(now.date(), "Example", url)] if key == "Fed" else [])
        with patch("phoenix.ui.updates.fed_scores", return_value={(url, "Example"): .34}):
            page = AppTest.from_file(str(APP), default_timeout=20).run()
            self.assertTrue(any("Tone +0.34" in m.value for m in page.markdown))
            self.updates.return_value = (now, [(now.date(), "Changed", url)])
            self.updates.side_effect = None
            page.run()
            self.assertFalse(any("Tone +0.34" in m.value for m in page.markdown))

    def test_line_preserves_missing_scores_and_dates(self):
        line = timeline([
            {"date": datetime(2026, 12, day, tzinfo=timezone.utc), "score": value, "headline": "A < B"}
            for day, value in [(18, -.6), (1, .7), (3, None)]
        ]).data[0]
        self.assertEqual(list(line.y), [.7, None, -.6])
        self.assertFalse(line.connectgaps)
        self.assertNotEqual(line.marker.color[0], line.marker.color[-1])
        self.assertIn("A &lt; B", line.customdata[0][2])

    def test_sentiment_suggestion_uses_calculated_tone(self):
        with patch("phoenix.ui.dashboard.disclosure_ids", return_value=frozenset({1, 2, 3})), \
             patch("phoenix.tools.sentiment._load_articles", return_value=self.load.return_value), \
             patch("phoenix.prompts.generate_response") as model, patch("phoenix.ui.chat.sleep"):
            page = AppTest.from_file(str(APP), default_timeout=20).run()
            page.button(key="suggest_News sentiment").click().run()
            self.assertFalse(page.exception)
            text = page.chat_message[-1].markdown[0].value
            self.assertIn("2 scored stories", text)
            self.assertIn("example.org/1", text)
            model.assert_not_called()

    def test_publisher_links_are_restricted_to_original_site(self):
        item = b"""<item><title>Example &amp; update</title>
        <link>https://techcrunch.com/2026/12/21/example/</link>
        <pubDate>Mon, 21 Dec 2026 12:00:00 GMT</pubDate></item>"""
        feed = b"<rss><channel>" + item + item.replace(b"techcrunch.com", b"example.org") + b"</channel></rss>"
        rows = parse_releases(feed, tech=True)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][1], "Example & update")

    def test_dashboard_and_permissions(self):
        self.load.return_value.append(article(4, .9, np.ones(2)))
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        self.assertFalse(page.exception)
        self.assertFalse(any(s.value == "Financial glossary" for s in page.subheader))
        self.assertTrue(any("#a6db54" in h.proto.body for h in page.get("html")))
        self.assertEqual(len(page.get("plotly_chart")), 1)
        headings = [h.value for h in page.subheader]
        self.assertLess(headings.index("News & filings"), headings.index("NVDA · Headline sentiment"))
        self.assertTrue(any("Switching news tabs" in c.value for c in page.caption))
        self.assertFalse(any(tab.get("plotly_chart") for tab in page.tabs))
        self.assertIn("NASDAQ:NVDA", page.get("iframe")[0].proto.srcdoc)
        self.assertTrue(any("Example 1" in m.value for m in page.markdown))
        self.assertFalse(any("Example 4" in m.value for m in page.markdown))
        page.selectbox[0].select("SPY").run()
        self.assertFalse(page.exception)
        self.assertIn("AMEX:SPY", page.get("iframe")[0].proto.srcdoc)
        self.load.assert_called_with("SPY", "NYSE Arca", frozenset({1, 2, 3}))
        with patch.dict(os.environ, {"PHOENIX_APPROVED_ARTICLE_IDS": ""}):
            page.run()
            self.assertFalse(page.get("plotly_chart"))
            self.assertFalse(any("Example 1" in m.value for m in page.markdown))
            self.assertEqual(self.load.call_count, 2)

    def test_failed_refresh_preserves_previous_report(self):
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        self.load.side_effect = RuntimeError("private")
        page.run()
        self.load.assert_called_once()
        page.session_state.news_snapshots[("NVDA", "NASDAQ")]["attempt"] -= timedelta(minutes=6)
        page.run()
        self.assertFalse(page.exception)
        self.assertIn("Refresh failed", page.warning[0].value)
        self.assertTrue(page.get("plotly_chart"))
        page.selectbox[0].select("MSFT").run()
        self.assertIn("Sentiment unavailable", page.warning[0].value)
        self.assertFalse(page.get("plotly_chart"))

    def test_calendar_expires(self):
        self.assertEqual(next_meeting(date(2027, 2, 1)), date(2027, 3, 16))
        self.assertIsNone(next_meeting(date(2028, 1, 1)))

    def test_releases_filter_and_deduplicate(self):
        item = b"""<item><title>Board update</title>
          <link>https://www.federalreserve.gov/newsevents/pressreleases/bcreg20261221a.htm</link>
          <pubDate>Mon, 21 Dec 2026 12:00:00 GMT</pubDate></item>"""
        other = item.replace(b"www.federalreserve.gov", b"example.org")
        data = b"<rss><channel>" + item * 2 + other + b"</channel></rss>"
        rows = parse_releases(data)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0][:2], (date(2026, 12, 21), "Board update"))
        with self.assertRaises(ValueError):
            parse_releases(b"<!DOCTYPE rss><rss/>")

    def test_official_news_isolation_and_stale_results(self):
        now = datetime(2026, 12, 24, tzinfo=timezone.utc)
        self.updates.side_effect = lambda key: (now, [(now.date(), key + " release", "https://example.org")])
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        self.assertFalse(page.exception)
        self.assertTrue(any("Fed release" in m.value for m in page.markdown))
        self.updates.side_effect = lambda key: (now, None)
        page.run()
        self.assertTrue(any("NVDA release" in m.value for m in page.markdown))
        self.assertTrue(any("Showing saved updates" in m.value for m in page.caption))
        page.selectbox[0].select("JPM").run()
        self.assertFalse(any("NVDA release" in m.value for m in page.markdown))
        self.assertTrue(any("Fed release" in m.value for m in page.markdown))
