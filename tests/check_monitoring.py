import os
import unittest
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier
from unittest.mock import patch

import httpx
from langsmith import utils

from phoenix.llm import generate_response
from phoenix.agents.graph import workflow
from phoenix.safety import monitoring as monitor
from phoenix.safety.guardrails import input_issue
from phoenix.safety.rate_limits import RateLimits
from phoenix.tools._common import reader


class MonitoringTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {
            "PHOENIX_TRACE_ENABLED": "1", "PHOENIX_TRACE_SAMPLE": "1",
            "PHOENIX_LANGSMITH_API_KEY": "fake-tracing-key",
            "PHOENIX_MODE": "development", "GEMINI_API_KEY": "fake", "GROQ_API_KEY": "fake",
        }, clear=True))
        self.enterContext(patch.object(monitor, "_sent", deque()))
        self.submit = self.enterContext(patch.object(monitor, "_submit"))

    def test_disabled_or_invalid_settings(self):
        for key, value in (("ENABLED", "0"), ("SAMPLE", "nan"), ("SAMPLE", "0"),
                           ("SAMPLE", "2"), ("DAILY", "-1"), ("DAILY", "bad")):
            with patch.dict(os.environ, {"PHOENIX_TRACE_" + key: value}), monitor.trace_request():
                pass
        with patch.dict(os.environ, PHOENIX_LANGSMITH_API_KEY=""), monitor.trace_request():
            pass
        self.submit.assert_not_called()

    def test_phone_context_does_not_block_ordinary_news(self):
        self.assertIsNone(input_issue("Did mobile sales increase 12% in 2025?"))
        self.assertTrue(input_issue("Call me at 2025550147"))

    def test_sampling_and_daily_expiry(self):
        os.environ.update(PHOENIX_TRACE_SAMPLE="0.25", PHOENIX_TRACE_DAILY="1")
        with patch.object(monitor, "random", side_effect=[.5, .2, .1, .1]), \
             patch.object(monitor, "monotonic", side_effect=[0, 86399, 86400]):
            self.assertEqual([monitor._sample() for _ in range(4)], [False, True, False, True])

    def test_automatic_trace_disabled_and_metadata_allowlisted(self):
        with patch.dict(os.environ, LANGSMITH_TRACING="true"), monitor.trace_request():
            self.assertFalse(utils.tracing_is_enabled())
            with monitor.span("events") as fields:
                fields.update(status="private", prompt="private", article_ids=[12, "private", False])
                with monitor.span("private"):
                    pass
        root, child = self.submit.call_args.args[0]
        self.assertEqual(child["parent_run_id"], root["id"])
        self.assertEqual(child["outputs"]["article_ids"], [12])
        self.assertNotIn("private", str([root, child]))

    def test_fallback_timing_and_usage(self):
        with patch("phoenix.llm.LIMITS", RateLimits()), patch("phoenix.llm.httpx.post", side_effect=[
            httpx.ReadTimeout("private"),
            httpx.Response(200, json={
                "choices": [{"finish_reason": "stop", "message": {"content": "private"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 5, "total_tokens": 19},
            }),
        ]), monitor.trace_request():
            self.assertEqual(generate_response("private", "private")["status"], "success")
        runs = self.submit.call_args.args[0]
        self.assertNotIn("private", str(runs))
        spans = {r["name"]: r["outputs"] for r in runs}
        self.assertEqual(spans["gemini"]["status"], "timeout")
        self.assertEqual(spans["groq"]["total_tokens"], 19)
        self.assertGreaterEqual(spans["generation"]["latency_ms"], 0)
        self.assertEqual(spans["request"]["status"], "partial")

    def test_concurrent_requests_and_parallel_specialists(self):
        barrier = Barrier(2)

        def execute(question):
            with monitor.trace_request():
                barrier.wait(timeout=5)
                workflow.invoke({"question": question, "symbol": None, "exchange": None,
                                 "findings": [], "selected_agents": []})

        with ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(execute, ["What is an ETF?", "What is the news sentiment?"]))
        traces = [call.args[0] for call in self.submit.call_args_list]
        self.assertEqual(len({runs[0]["id"] for runs in traces}), 2)
        for runs in traces:
            self.assertEqual({run["trace_id"] for run in runs}, {runs[0]["id"]})
            names = {r["name"] for r in runs}
            self.assertNotEqual("explainer" in names, {"events", "sentiment"} <= names)

    def test_export_failure_never_replaces_application_error(self):
        self.submit.side_effect = RuntimeError("offline")
        with monitor.trace_request():
            pass
        with self.assertRaisesRegex(ValueError, "private"), monitor.trace_request():
            raise ValueError("private")
        self.assertNotIn("private", str(self.submit.call_args))

    def test_transport_stops_on_error_and_releases_slot(self):
        with patch.object(monitor, "_slots") as slots, patch("httpx.Client") as client:
            post = client.return_value.__enter__.return_value.post
            for error in (httpx.Response(429), httpx.ConnectError("private")):
                post.side_effect = [error]
                monitor._send([{}, {}])
            self.assertEqual(post.call_count, 2)
            self.assertEqual(slots.release.call_count, 2)
            self.assertFalse(client.call_args.kwargs["follow_redirects"])

    def test_database_tools_start_read_only(self):
        for target in ("local", "supabase"):
            with patch.dict(os.environ, PHOENIX_DATABASE=target), patch("phoenix.tools._common.connect") as connect:
                with reader() as conn:
                    connect.assert_called_once_with("reader", local=target == "local")
                    self.assertEqual(conn.execute.call_args_list[0].args, ("SET TRANSACTION READ ONLY",))


if __name__ == "__main__":
    unittest.main()
