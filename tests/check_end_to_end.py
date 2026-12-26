import argparse
import json
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
from dotenv import dotenv_values
from streamlit.testing.v1 import AppTest

from phoenix.agents import specialists
from phoenix.safety.rate_limits import RateLimits
from phoenix.tools._common import result


ROOT = Path(__file__).resolve().parents[1]
LOCAL = False


def app() -> AppTest:
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=45).run()


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch("phoenix.ui.dashboard.disclosure_ids", return_value=frozenset()))
        self.enterContext(patch("phoenix.ui.news.render_updates"))
        self.enterContext(patch.dict(os.environ, {
            "PHOENIX_DATABASE": "local",
            "PHOENIX_MODE": "public", "GROQ_API_KEY": "dummy", "PHOENIX_APPROVED_ARTICLE_IDS": "",
            "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
        }))
        self.enterContext(patch("phoenix.ui.chat.sleep"))
        self.enterContext(patch("phoenix.llm.LIMITS", RateLimits()))
        self.post = self.enterContext(patch("phoenix.llm.httpx.post"))
        self.sec = self.enterContext(patch.object(specialists, "search_sec_filings",
                                                  return_value=result("no_results")))
        self.page = app()

    def submit(self, text):
        self.page.chat_input[0].set_value(text).run()
        self.assertFalse(self.page.exception)
        return self.page.chat_message[-1].markdown[0].value

    def test_app_defaults_to_hosted_reader(self):
        for mode in ("development", "public"):
            with self.subTest(mode=mode), patch.dict(os.environ, {"PHOENIX_MODE": mode}):
                os.environ.pop("PHOENIX_DATABASE", None)
                with patch("phoenix.tools._common.connect", side_effect=RuntimeError("offline")) as db:
                    self.submit("Show NVDA news")
                db.assert_called_once_with("reader", local=False)

    def test_database_failure(self):
        with patch("phoenix.tools._common.connect", side_effect=RuntimeError("private detail")) as db:
            text = self.submit("Show NVDA news")
        db.assert_called_once_with("reader", local=True)
        self.assertIn("sources were unavailable", text)
        self.assertNotIn("private detail", str(self.page.session_state.conversations))
        self.post.assert_not_called()

    def test_invalid_provider_citation(self):
        content = json.dumps({
            "claims": [{"text": "Unsupported claim.", "source_ids": ["glossary:stock"]}],
            "limitations": [], "insufficient_evidence": False,
        })
        self.post.return_value = httpx.Response(200, json={
            "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        })
        self.assertIn("exchange-traded fund", self.submit("Define ETF"))
        self.assertNotIn("Unsupported claim", str(self.page.session_state.conversations))
        self.assertEqual(self.page.expander[0].label, "Sources (1)")
        self.assertIn("glossary:etf", str(self.page.session_state.conversations))
        self.assertNotIn("glossary:stock", str(self.page.session_state.conversations))

    def test_filing_link_and_quota_cooldown(self):
        link = "https://www.sec.gov/Archives/edgar/data/1/000000000025000001/doc.htm"
        self.sec.return_value = result("success", sources=[{
            "source_id": "sec:0000000000-25-000001", "evidence_type": "filing_metadata",
            "form": "10-Q", "filing_date": "2025-01-01", "url": link,
        }])
        self.post.return_value = httpx.Response(429, headers={"Retry-After": "60"})
        with patch.object(specialists, "search_company_news", return_value=result("no_results")):
            text = self.submit("Show NVDA SEC filings")
        self.assertIn(f"[¹]({link})", text)
        self.assertIn("10-Q", text)
        self.assertIn("temporarily unavailable", self.submit("Define ETF"))
        self.post.assert_called_once()

    def test_local_filtered_news(self):
        if not LOCAL:
            self.skipTest("Pass --local for read-only PostgreSQL integration")
        reports = []
        sentiment = specialists.get_news_sentiment

        def capture(symbol, exchange):
            report = sentiment(symbol, exchange)
            reports.append(report)
            return report

        with patch.object(specialists, "get_news_sentiment", side_effect=capture) as tool:
            text = self.submit("What is NVDA news sentiment?")
        tool.assert_called_once_with("NVDA", "NASDAQ")
        self.assertEqual(reports[0]["status"], "success")
        self.assertGreater(reports[0]["data"]["scored_stories"], 0)
        self.assertIn("permitted evidence", text)
        self.assertTrue(any("Results available" in m.value for m in self.page.status[0].markdown))
        self.post.assert_not_called()


def check_live(provider: str) -> None:
    key_name = f"{provider.upper()}_API_KEY"
    key = os.getenv(key_name) or dotenv_values(ROOT / ".env", interpolate=False).get(key_name)
    if not key:
        raise SystemExit(f"{provider}: missing configuration")
    settings = {
        "PHOENIX_MODE": "public" if provider == "groq" else "development",
        key_name: key, "PHOENIX_APPROVED_ARTICLE_IDS": "",
        "LANGSMITH_TRACING": "false", "LANGCHAIN_TRACING_V2": "false",
    }
    expected_host = "api.groq.com" if provider == "groq" else "generativelanguage.googleapis.com"
    post = httpx.post
    attempts = []

    def glossary_post(url, **kwargs):
        payload = kwargs["json"]
        prompt = (payload["messages"][1]["content"] if provider == "groq"
                  else payload["contents"][0]["parts"][0]["text"])
        data = json.loads(prompt)
        if (attempts or httpx.URL(url).host != expected_host or data["question"] != "Define ETF"
                or [item["source_id"] for item in data["evidence"]] != ["glossary:etf"]):
            raise RuntimeError("Unexpected live request")
        attempts.append("connection failed")
        response = post(url, **kwargs)
        attempts[0] = response.status_code
        return response

    with patch.dict(os.environ, settings, clear=False), patch("phoenix.ui.chat.MODES", {
        settings["PHOENIX_MODE"]: (provider,),
    }), patch("phoenix.llm.httpx.post", side_effect=glossary_post):
        page = app()
        page.chat_input[0].set_value("Define ETF").run()
        page.run()
        if page.exception or attempts != [200] or len(page.expander) != 1:
            raise SystemExit(f"{provider}: HTTP {attempts}, no validated answer")
        answer = page.chat_message[1].markdown[0].value
        if "¹" not in answer or "Phoenix glossary" not in page.expander[0].markdown[0].value:
            raise SystemExit(f"{provider}: missing glossary reference")
        print(f"{provider}: HTTP 200, cited answer after rerun, {len(answer)} characters")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--live", choices=("gemini", "groq"))
    modes.add_argument("--local", action="store_true")
    args = parser.parse_args()
    LOCAL = args.local
    if args.live:
        check_live(args.live)
    else:
        unittest.main(argv=["check_end_to_end"])
