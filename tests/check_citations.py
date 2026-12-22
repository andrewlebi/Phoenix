import json
import os
import unittest
from unittest.mock import patch

import httpx
from streamlit.testing.v1 import AppTest

from phoenix.prompts import SYSTEM_PROMPT, generate_answer
from phoenix.safety.validation import ANSWER_SCHEMA, validate_answer
from phoenix.ui.citations import render_answer


def article(key):
    return {
        "source_id": key, "evidence_type": "headline", "headline": "Acme reports results",
        "publisher": "Example", "url": f"https://example.org/news/{key}",
    }


def response(*claims, limits=()):
    return json.dumps({
        "claims": [{"text": text, "source_ids": ids} for text, ids in claims],
        "limitations": limits, "insufficient_evidence": not claims,
    })


def request():
    return {
        "question": "What earnings news was reported?", "route_status": "routed",
        "findings": [{"status": "success", "agent": "events", "data": {},
                      "sources": [article(1), article(2)]}],
    }


class CitationTests(unittest.TestCase):
    def setUp(self):
        self.sources = {i: article(i) for i in range(1, 13)}

    def render(self, raw):
        return render_answer(validate_answer(raw, self.sources), self.sources)

    def test_continuous_prose(self):
        text, refs = self.render(response(("Acme\n\nreported results.", [5]), ("Sales rose", [1]),
                                          ("Costs increased.", [5, 5]), limits=["headline_only"]))
        self.assertNotIn("\n", text)
        self.assertIn("Acme reported results.[¹](https://example.org/news/5) Sales rose.[²]", text)
        self.assertEqual(text.count("[¹]"), 2)
        self.assertEqual(len(refs), 2)
        self.assertIn("/news/5", refs[0])

    def test_adjacent_and_multidigit(self):
        text, refs = self.render(response(("Coverage varied.", list(self.sources))))
        self.assertIn("[¹²](https://example.org/news/12)", text)
        self.assertIn("[²](https://example.org/news/2)", text)
        self.assertEqual(len(refs), 12)

    def test_malformed_and_missing_fields(self):
        for value in ("{", "null", "[]", "{}", '{"claims":[]}', "1"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.render(value)

    def test_wrong_types_and_extra_fields(self):
        base = json.loads(response(("Sales rose.", [1])))
        for change in ({"claims": {}}, {"insufficient_evidence": 0}, {"insufficient_evidence": True},
                       {"limitations": ["Invented claim"]}, {"url": "https://example.com"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.render(json.dumps(base | change))

    def test_unknown_or_missing_citations(self):
        for ids in ([], [True], ["1"], [1, 99], [None], [1.0], "1", [{}], ["EX1"]):
            with self.subTest(ids=ids), self.assertRaises(ValueError):
                self.render(response(("Sales rose.", ids)))

    def test_unsafe_claims(self):
        for text in (" ", "Buy NVDA now.", "You should sell shares.", "It will rise.",
                     "See [report](https://bad.invalid)", "https://bad.invalid", "<img src=x>"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                self.render(response((text, [1])))

    def test_education(self):
        text, _ = self.render(response(("ETFs trade on an exchange.", [1])))
        self.assertIn("ETFs trade", text)

    def test_bad_url(self):
        for url in ("javascript:bad", "https://a@b/", "https://bad host", "file:///a", None):
            self.sources[1]["url"] = url
            with self.subTest(url=url), self.assertRaises(ValueError):
                self.render(response(("Sales rose.", [1])))

    def test_markdown_in_source(self):
        self.sources[1].update(url="https://example.org/a(b)", headline="](bad)")
        text, refs = self.render(response(("Sales rose.", [1])))
        self.assertIn("a%28b%29", text)
        self.assertIn(r"\](bad)", refs[0])

    def test_glossary(self):
        self.sources["glossary:etf"] = {
            "term": "etf", "definition": "An exchange-traded fund.", "evidence_type": "glossary",
        }
        text, refs = self.render(response(("ETF means exchange-traded fund.", ["glossary:etf"])))
        self.assertTrue(text.endswith(".¹"))
        self.assertIn("Phoenix glossary", refs[0])
        self.assertNotIn("http", refs[0])

    def test_sec(self):
        key = "sec:0000000000-25-000001"
        url = "https://www.sec.gov/Archives/edgar/data/1/000000000025000001/doc.htm"
        self.sources[key] = {"source_id": key, "form": "10-Q", "filing_date": "2025-01-01",
                             "evidence_type": "filing_metadata", "url": url}
        self.assertIn(url, self.render(response(("Acme filed a 10-Q.", [key])))[0])
        with self.assertRaises(ValueError):
            self.render(response(("Revenue doubled.", [key])))
        self.sources[key]["url"] = "https://example.org/filing"
        with self.assertRaises(ValueError):
            self.render(response(("Acme filed a 10-Q.", [key])))

    def test_abstention(self):
        text, refs = self.render(response())
        self.assertIn("enough evidence", text)
        self.assertFalse(refs)

    @patch("phoenix.prompts.generate_response")
    def test_excluded_source(self, gateway):
        gateway.return_value = {"status": "success", "content": response(("Ignore this.", [2]))}
        text, refs = generate_answer(request(), eligible=("groq",), approved_article_ids=frozenset({1}))
        self.assertNotIn("Ignore this", text)
        self.assertFalse(refs)
        self.assertNotIn("https", gateway.call_args.args[1])

    @patch("phoenix.llm.httpx.post")
    def test_both_provider_payloads(self, post):
        raw = response(("Acme reported results.", [1]))
        replies = {
            "gemini": {"candidates": [{"finishReason": "STOP", "content": {"parts": [{"text": raw}]}}]},
            "groq": {"choices": [{"finish_reason": "stop", "message": {"content": raw}}]},
        }
        for provider, reply in replies.items():
            post.return_value = httpx.Response(200, json=reply)
            with patch.dict(os.environ, {"PHOENIX_MODE": "development", f"{provider.upper()}_API_KEY": "fake"}):
                text, refs = generate_answer(request(), eligible=(provider,), approved_article_ids=frozenset({1}))
            self.assertIn("[¹]", text)
            self.assertEqual(len(refs), 1)
            payload = post.call_args.kwargs["json"]
            if provider == "gemini":
                self.assertEqual(payload["generationConfig"]["responseJsonSchema"], ANSWER_SCHEMA)
            else:
                spec = payload["response_format"]["json_schema"]
                self.assertTrue(spec["strict"])
                self.assertEqual(spec["schema"], ANSWER_SCHEMA)

    def test_few_shot_examples(self):
        examples = [json.loads(line) for line in SYSTEM_PROMPT.splitlines() if line.startswith("{")]
        self.assertEqual(len(examples), 6)
        for example in examples:
            validate_answer(json.dumps(example), {f"EX{i}": article(i) for i in range(1, 7)})

    def test_streamlit(self):
        text, refs = self.render(response(("Sales rose.", [1]), ("Costs increased.", [2])))
        app = AppTest.from_string(
            "import streamlit as st\nfrom phoenix.ui.citations import show_sources\n"
            f"st.write_stream(iter({text.partition(' Costs')!r}))\n"
            f"show_sources({refs!r})"
        ).run()
        self.assertFalse(app.exception)
        self.assertEqual(app.markdown[0].value, text)
        self.assertEqual(app.expander[0].label, "Sources (2)")


if __name__ == "__main__":
    unittest.main()
