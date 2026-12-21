import os
import sys
import unittest
from datetime import UTC, datetime
from unittest.mock import patch

import numpy as np

from phoenix.tools._common import reader
from phoenix.tools.company import search_company_news
from phoenix.tools.events import get_upcoming_events, search_sec_filings, search_world_events
from phoenix.tools.glossary import search_financial_glossary
from phoenix.tools.market import get_market_context
from phoenix.tools.sentiment import get_news_coverage, get_news_sentiment, get_top_stories


LOCAL = "--local" in sys.argv
NVDA = ("NVDA", "NASDAQ")
LOAD = "phoenix.tools.sentiment._load_articles"


def article(number, score, vector):
    return {
        "article_id": number,
        "headline": f"Example {number}",
        "publisher": f"Publisher {number}",
        "url": f"https://example.org/{number}",
        "published_at": datetime(2026, 1, 1, tzinfo=UTC),
        "score": score,
        "embedding": np.array(vector) if vector is not None else None,
    }


class SentimentTests(unittest.TestCase):
    def setUp(self):
        self.rows = [
            article(1, 0.8, [1, 0]),
            article(2, 0.4, [1, 0]),
            article(3, -0.2, [0, 1]),
        ]

    def test_equal_story_weight(self):
        with patch(LOAD, return_value=self.rows):
            response = get_news_sentiment(*NVDA)
        self.assertEqual(response["status"], "success")
        self.assertAlmostEqual(response["data"]["sentiment_score"], 0.2)
        self.assertEqual(len(response["sources"]), 3)

    def test_missing_prediction(self):
        self.rows[2]["score"] = None
        with patch(LOAD, return_value=self.rows):
            data = get_news_coverage(*NVDA)["data"]
        self.assertEqual(data["publisher_count"], 3)
        self.assertEqual(data["story_count"], 2)
        self.assertEqual(data["scored_articles"], 2)
        self.assertEqual(data["scored_stories"], 1)
        self.assertAlmostEqual(data["sentiment_score"], 0.6)

    def test_no_predictions(self):
        with patch(LOAD, return_value=[article(1, None, [1, 0])]):
            response = get_news_sentiment(*NVDA)
            self.assertEqual(get_news_coverage(*NVDA)["status"], "success")
        self.assertEqual(response["status"], "insufficient_evidence")
        self.assertIsNone(response["data"]["sentiment_score"])

    def test_neutral_is_a_score(self):
        with patch(LOAD, return_value=[article(1, 0, [1, 0])]):
            response = get_news_sentiment(*NVDA)
        self.assertEqual(response["status"], "success")
        self.assertEqual(response["data"]["sentiment_score"], 0)

    def test_missing_embedding(self):
        with patch(LOAD, return_value=[article(1, 1, None)]):
            response = get_top_stories(*NVDA)
            self.assertEqual(get_news_sentiment(*NVDA)["status"], "insufficient_evidence")
        self.assertEqual(response["status"], "insufficient_evidence")
        self.assertEqual(response["data"]["ungrouped_articles"], 1)

    def test_top_story_preserves_both_sources(self):
        with patch(LOAD, return_value=self.rows):
            response = get_top_stories(*NVDA, limit=1)
            self.assertEqual(response, get_top_stories(*NVDA, limit=1))
        self.assertEqual(response["data"]["stories"][0]["source_ids"], [1, 2])
        self.assertEqual([s["source_id"] for s in response["sources"]], [1, 2])

    def test_empty(self):
        with patch(LOAD, return_value=[]):
            for tool in (get_news_coverage, get_news_sentiment, get_top_stories):
                self.assertEqual(tool(*NVDA)["status"], "no_results")


class ToolTests(unittest.TestCase):
    def test_glossary(self):
        for term in ("ETF", "ETFs", "exchange-traded fund"):
            response = search_financial_glossary(term)
            self.assertEqual(response["data"]["term"], "etf")
            self.assertEqual(response["sources"][0]["source_id"], "glossary:etf")
        self.assertEqual(search_financial_glossary("unknown")["status"], "no_results")

    def test_unavailable_feeds(self):
        for response in (get_upcoming_events("NVDA"), search_world_events("tariffs")):
            self.assertEqual(response["status"], "insufficient_evidence")
            self.assertEqual(response["sources"], [])
            self.assertIn("unavailable", response["data"]["reason"])

    def test_bad_inputs(self):
        for response in (
            search_company_news("", *NVDA), get_market_context(*NVDA, limit=True),
            get_news_sentiment(" ", "NASDAQ"), get_top_stories(*NVDA, limit=101),
            get_news_coverage("NVDA", ""), search_sec_filings("NVDA", 0),
            search_world_events(""), get_upcoming_events(""), search_financial_glossary(" "),
        ):
            self.assertEqual(response["status"], "error")
            self.assertEqual(response["sources"], [])

    @patch("phoenix.tools._common.connect", side_effect=RuntimeError("private detail"))
    def test_database_error(self, connection):
        for response in (get_news_coverage(*NVDA), get_market_context(*NVDA),
                         search_company_news("chips", *NVDA)):
            self.assertEqual(response["status"], "error")
            self.assertNotIn("private detail", str(response))
        connection.assert_called_with("reader", local=True)

    @patch("phoenix.tools.events.fetch_submissions")
    def test_missing_sec_configuration(self, fetch):
        with patch.dict(os.environ, {"SEC_CONTACT_EMAIL": ""}):
            for symbol in ("NVDA", "UNKNOWN"):
                self.assertEqual(search_sec_filings(symbol)["status"], "insufficient_evidence")
        fetch.assert_not_called()

    @patch.dict(os.environ, {"SEC_CONTACT_EMAIL": "test@example.org"})
    @patch("phoenix.tools.events.fetch_submissions")
    def test_filings(self, fetch):
        fetch.return_value = {"cik": 1045810, "filings": {"recent": {
            "form": ["4", "10-Q"], "filingDate": ["2026-02-02"] * 2,
            "reportDate": ["2026-01-31"] * 2, "acceptanceDateTime": ["2026-02-02T16:00:00Z"] * 2,
            "accessionNumber": ["a", "0001045810-26-000001"], "primaryDocument": ["a.htm", "b.htm"],
        }}}
        response = search_sec_filings("nvda", 1)
        fetch.assert_called_once_with("0001045810", "test@example.org")
        self.assertEqual(response["sources"][0]["form"], "10-Q")
        self.assertEqual(response["sources"][0]["source_id"], "sec:0001045810-26-000001")
        self.assertTrue(response["sources"][0]["url"].endswith("/b.htm"))
        fetch.side_effect = RuntimeError("test@example.org")
        failure = search_sec_filings("NVDA")
        self.assertEqual(failure["status"], "error")
        self.assertNotIn("test@example.org", str(failure))


@unittest.skipUnless(LOCAL, "Pass --local for Phoenix PostgreSQL checks")
class LocalToolTests(unittest.TestCase):
    def test_reader_permissions(self):
        with reader() as conn:
            row = conn.execute("""
                SELECT current_database(), current_user, current_setting('transaction_read_only'),
                       has_table_privilege(current_user, 'public.articles', 'UPDATE')
            """).fetchone()
        self.assertEqual(row, ("phoenix_test", "phoenix_reader", "on", False))

    def test_sources(self):
        response = search_company_news("Senate testimony", *NVDA, limit=2)
        self.assertEqual(response["status"], "success")
        self.assertEqual(len(response["sources"]), 2)
        self.assertIn("testimony", response["sources"][0]["headline"].lower())
        self.assertEqual(response, search_company_news("Senate testimony", *NVDA, limit=2))
        self.assertTrue(get_market_context(*NVDA)["sources"])

    def test_coverage(self):
        data = get_news_coverage(*NVDA)["data"]
        self.assertGreaterEqual(data["article_count"], 6)
        self.assertGreaterEqual(data["scored_stories"], 1)
        self.assertEqual(data["sentiment_score"], get_news_sentiment(*NVDA)["data"]["sentiment_score"])
        self.assertEqual(len(get_top_stories(*NVDA, limit=1)["data"]["stories"]), 1)

    def test_unknown_security(self):
        self.assertEqual(get_news_coverage("UNKNOWN", "NASDAQ")["status"], "no_results")
        self.assertEqual(search_company_news("chips", "NVDA", "NYSE")["status"], "no_results")


if __name__ == "__main__":
    if LOCAL:
        sys.argv.remove("--local")
    unittest.main()
