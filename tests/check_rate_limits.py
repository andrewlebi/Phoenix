import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import httpx

from phoenix.llm import generate_response
from phoenix.prompts import generate_answer
from phoenix.safety.rate_limits import RateLimits, retry_seconds


def success():
    return httpx.Response(200, json={
        "choices": [{"finish_reason": "stop", "message": {"content": "Draft"}}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 20, "total_tokens": 80},
    })


def research():
    return {
        "question": "What is the news sentiment?", "route_status": "routed",
        "findings": [{
            "agent": "sentiment", "status": "success",
            "data": {"tool": "get_news_sentiment", "article_count": 2,
                     "story_count": 1, "scored_stories": 1, "sentiment_score": 0.25},
            "sources": [
                {"source_id": i, "headline": title, "publisher": "Example",
                 "evidence_type": "headline", "url": f"https://example.org/{i}"}
                for i, title in enumerate(["Results announced", "Sales increased"], 1)
            ],
        }],
    }


class BudgetTests(unittest.TestCase):
    def setUp(self):
        self.now = 0
        self.limits = RateLimits(lambda: self.now)
        self.enterContext(patch.dict(os.environ, {
            "PHOENIX_MODE": "development", "GEMINI_API_KEY": "fake", "GROQ_API_KEY": "fake",
        }, clear=True))
        self.enterContext(patch("phoenix.llm.LIMITS", self.limits))
        self.post = self.enterContext(patch("phoenix.llm.httpx.post"))

    def test_groq_headroom(self):
        self.assertIsNone(self.limits.reserve("groq", 7001))
        self.assertIsNotNone(self.limits.reserve("gemini", 7001))
        for i in range(90):
            self.now = i * 61
            self.assertIsNotNone(self.limits.reserve("groq", 1))
        self.assertIsNone(self.limits.reserve("groq", 1))

    def test_session_windows(self):
        os.environ.update(PHOENIX_SESSION_RPM="1", PHOENIX_SESSION_RPH="2")
        self.assertTrue(self.limits.admit("a"))
        self.assertFalse(self.limits.admit("a"))
        self.assertTrue(self.limits.admit("b"))
        self.now = 60
        self.assertTrue(self.limits.admit("a"))
        self.now = 3599
        self.assertFalse(self.limits.admit("a"))
        self.now = 3600
        self.assertTrue(self.limits.admit("a"))
        self.assertNotIn("b", self.limits.sessions)

    def test_shared_chat_limit_across_sessions(self):
        os.environ["PHOENIX_CHAT_GLOBAL_RPM"] = "1"
        chat = RateLimits(lambda: self.now, research=True)
        self.assertTrue(chat.admit("a"))
        self.assertFalse(chat.admit("b"))
        self.assertNotIn("b", chat.sessions)
        self.assertTrue(self.limits.admit("b"))
        self.now = 60
        self.assertTrue(chat.admit("b"))

    def test_atomic_reservation(self):
        os.environ["PHOENIX_GROQ_RPM"] = "1"
        barrier = Barrier(8)

        def attempt(_):
            barrier.wait(timeout=5)
            return self.limits.reserve("groq", 100) is not None

        with ThreadPoolExecutor(8) as pool:
            self.assertEqual(sum(pool.map(attempt, range(8))), 1)

    def test_daily_windows(self):
        os.environ.update(PHOENIX_GROQ_RPD="1", PHOENIX_GEMINI_TPD="100")
        self.assertIsNotNone(self.limits.reserve("groq", 90))
        self.assertIsNotNone(self.limits.reserve("gemini", 90))
        self.now = 86399
        self.assertIsNone(self.limits.reserve("groq", 1))
        self.assertIsNone(self.limits.reserve("gemini", 11))
        self.now = 86400
        self.assertIsNotNone(self.limits.reserve("groq", 90))
        self.assertIsNotNone(self.limits.reserve("gemini", 90))

    def test_token_reservation(self):
        os.environ["PHOENIX_GROQ_TPM"] = "100"
        reservation = self.limits.reserve("groq", 100)
        self.assertIsNone(self.limits.reserve("groq", 1))
        self.limits.reconcile(reservation, 25)
        self.assertIsNotNone(self.limits.reserve("groq", 75))
        self.now = 60
        self.assertIsNotNone(self.limits.reserve("groq", 100))

    def test_configuration_fails_closed(self):
        for value in ("bad", "0", "-1"):
            os.environ["PHOENIX_GROQ_TPM"] = value
            result = generate_response("system", "question", eligible=("groq",))
            self.assertEqual(result["status"], "rate_limited")
        self.post.assert_not_called()

    def test_shared_across_sessions(self):
        os.environ.update(PHOENIX_MODE="public", PHOENIX_GROQ_RPM="1")
        self.post.return_value = success()
        self.assertEqual(generate_response("s", "q", session_id="a")["status"], "success")
        self.assertEqual(generate_response("s", "q", session_id="b")["status"], "rate_limited")
        self.post.assert_called_once()
        self.assertEqual(self.limits.attempts["groq"][0].tokens, 80)

    def test_no_usage_keeps_reservation(self):
        self.post.side_effect = httpx.ReadTimeout("timeout")
        generate_response("s", "q", eligible=("groq",))
        self.assertGreater(self.limits.attempts["groq"][0].tokens, 1536)

    def test_single_session_charge_and_cooldown(self):
        self.post.side_effect = [httpx.Response(429, headers={"Retry-After": "30"}), success(),
                                 success(), httpx.Response(403)]
        self.assertEqual(generate_response("s", "q")["provider"], "groq")
        self.assertEqual(len(self.limits.sessions["default"]), 1)
        self.assertEqual(len(self.limits.attempts["gemini"]), 1)
        self.assertEqual(len(self.limits.attempts["groq"]), 1)
        self.now = 29
        self.assertEqual(generate_response("s", "q")["provider"], "groq")
        self.now = 30
        self.assertEqual(generate_response("s", "q")["provider"], "gemini")
        self.assertEqual(self.post.call_count, 4)

    def test_cooldown_header(self):
        for header in (None, "bad", "-2"):
            self.assertEqual(retry_seconds(header), 60)
        with patch("phoenix.safety.rate_limits.time", return_value=0):
            self.assertEqual(retry_seconds("Thu, 01 Jan 1970 00:02:00 GMT"), 120)
        self.limits.cooldown("groq", "50")
        self.limits.cooldown("groq", "5")
        self.now = 10
        self.assertIsNone(self.limits.reserve("groq", 1))

    def test_facts_only_on_outage(self):
        self.post.side_effect = [httpx.Response(503), httpx.Response(503)]
        text, refs = generate_answer(research(), eligible=("gemini", "groq"),
                                     approved_article_ids=frozenset({1, 2}))
        self.assertEqual(len(refs), 2)
        self.assertIn("+0.25", text)
        self.assertIn("Results announced", text)
        self.assertNotIn("\n", text)
        self.assertEqual(self.post.call_count, 2)

    def test_session_limit_filtered_sources(self):
        os.environ["PHOENIX_SESSION_RPM"] = "1"
        self.assertTrue(self.limits.admit("visitor"))
        text, refs = generate_answer(research(), eligible=("groq",), session_id="visitor",
                                     approved_article_ids=frozenset({1}))
        self.assertEqual(len(refs), 1)
        self.assertNotIn("Sales increased", text)
        self.assertNotIn("+0.25", text)
        self.post.assert_not_called()

    def test_no_fallback_after_safety_block(self):
        self.post.return_value = httpx.Response(200, json={"promptFeedback": {"blockReason": "SAFETY"}})
        text, refs = generate_answer(research(), eligible=("gemini", "groq"),
                                     approved_article_ids=frozenset({1, 2}))
        self.assertFalse(refs)
        self.assertNotIn("Results announced", text)
        self.post.assert_called_once()

    def test_glossary_and_filings_during_cooldown(self):
        self.limits.cooldown("groq", "30")
        request = research()
        request["question"] = "What is an ETF?"
        finding = request["findings"][0]
        finding.update(agent="explainer", sources=[{
            "source_id": "glossary:etf", "evidence_type": "glossary",
        }])
        text, refs = generate_answer(request, eligible=("groq",))
        self.assertIn("exchange-traded fund", text)
        self.assertIn("Phoenix glossary", refs[0])
        request["question"] = "Show SEC filings"
        finding.update(agent="events", sources=[{
            "source_id": "sec:0000000000-25-000001", "evidence_type": "filing_metadata",
            "form": "10-Q", "filing_date": "2025-01-01",
            "url": "https://www.sec.gov/Archives/edgar/data/1/000000000025000001/doc.htm",
        }])
        text, refs = generate_answer(request, eligible=("groq",))
        self.assertIn("10-Q", text)
        self.assertIn("www.sec.gov", refs[0])
        self.post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
