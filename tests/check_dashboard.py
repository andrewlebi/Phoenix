import os
import unittest
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from phoenix.ui.charts import timeline
from phoenix.ui.dashboard import next_meeting
from phoenix.ui.news import group_news


APP = Path(__file__).resolve().parents[1] / "app.py"


def article(key, score, embedding):
    return dict(article_id=key, headline=f"Example {key}", publisher="Test",
                url=f"https://example.org/{key}", score=score, embedding=embedding,
                published_at=datetime(2026, 12, 1, tzinfo=timezone.utc))


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "PHOENIX_MODE": "public", "PHOENIX_APPROVED_ARTICLE_IDS": "1,2,3",
            "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
        }))
        self.load = self.enterContext(patch("phoenix.ui.news._load_articles"))
        self.load.return_value = [article(1, .8, np.array([1., 0.])),
                                  article(2, .4, np.array([1., 0.])),
                                  article(3, -.6, np.array([0., 1.]))]

    def test_daily_tone_weights_stories_equally(self):
        coverage, stories = group_news(self.load.return_value)
        self.assertEqual(coverage["story_count"], 2)
        chart = timeline(stories)
        self.assertEqual(list(chart.data[0].y), [2])
        self.assertAlmostEqual(chart.data[1].y[0], 0.)

    def test_no_score_without_evidence(self):
        rows = [article(1, .5, None), article(2, None, np.ones(2))]
        coverage, stories = group_news(rows)
        self.assertEqual(len(stories), 2)
        self.assertIsNone(coverage["sentiment_score"])
        self.assertEqual(coverage["ungrouped_articles"], 1)

    def test_dashboard_and_permissions(self):
        self.load.return_value.append(article(4, .9, np.ones(2)))
        page = AppTest.from_file(str(APP), default_timeout=20).run()
        self.assertFalse(page.exception)
        self.assertEqual(len(page.get("plotly_chart")), 1)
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
        self.assertIn("News unavailable", page.warning[0].value)
        self.assertFalse(page.get("plotly_chart"))

    def test_calendar_expires(self):
        self.assertEqual(next_meeting(date(2027, 2, 1)), date(2027, 3, 16))
        self.assertIsNone(next_meeting(date(2028, 1, 1)))
