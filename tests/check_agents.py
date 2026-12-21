import sys
import unittest
from copy import deepcopy
from unittest.mock import patch

from langgraph.graph import END, START, StateGraph

from phoenix.agents import specialists as nodes
from phoenix.agents.state import PhoenixState
from phoenix.agents.supervisor import select_agents, supervisor_node
from phoenix.tools._common import result


LOCAL = "--local" in sys.argv


def request(question="Senate testimony", symbol="NVDA", exchange="NASDAQ") -> PhoenixState:
    return PhoenixState(
        question=question, symbol=symbol, exchange=exchange, selected_agents=[], findings=[]
    )


def by_tool(update):
    return {finding["data"]["tool"]: finding for finding in update["findings"]}


class SupervisorTests(unittest.TestCase):
    def test_glossary_routes_are_answerable(self):
        for question in ("What is an ETF?", "What is inflation?", "Define market capitalization",
                         "What does earnings guidance mean?", "What's an exchange-traded fund?"):
            with self.subTest(question=question):
                self.assertEqual(select_agents(question), ["explainer"])
                finding = nodes.explainer_agent(request(question, None, None))["findings"][0]
                self.assertEqual(finding["status"], "success")

    def test_standard_routes(self):
        cases = {
            "Why is NVIDIA falling?": ["market", "events", "sentiment"],
            "Why is Apple's coverage negative?": ["events", "sentiment"],
            "What's NVIDIA's latest 10-Q?": ["events"],
            "What upcoming events could affect Tesla?": ["events", "outlook"],
            "How could tariffs affect chip companies?": ["market", "events", "outlook"],
            "What are Microsoft's latest announcements?": ["events"],
            "How much news coverage has NVIDIA received?": ["sentiment"],
            "What is NVIDIA's news sentiment?": ["events", "sentiment"],
            "Why did NVIDIA lower its earnings guidance?": ["events", "outlook"],
            "Show SEC filings and upcoming catalysts": ["events", "outlook"],
            "Why is NVDA falling despite positive earnings?": ["market", "events", "sentiment"],
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(select_agents(question), expected)
                self.assertEqual(select_agents(question.upper()), expected)

    def test_deterministic_and_unique(self):
        question = "  NVDA    falling, dropping and   falling again after earnings? "
        self.assertEqual(select_agents(question), ["market", "events", "sentiment"])
        self.assertEqual(select_agents(question), select_agents(question))

    def test_blank_is_ignored(self):
        for question in ("", "    ", "\n\t ", "\u00a0\u2003"):
            self.assertEqual(supervisor_node(request(question)), {
                "selected_agents": [], "route_status": "ignored", "route_message": None,
            })

    def test_ambiguous_requires_clarification(self):
        for question in ("What about next week?", "Why is it down?", "What about them?",
                         "What's happening?", "Is that bad?", "???", "Tell me more"):
            decision = supervisor_node(request(question, None, None))
            self.assertEqual(decision["route_status"], "clarify")
            self.assertTrue(decision["route_message"])
            self.assertEqual(decision["selected_agents"], [])

    def test_scope_takes_priority(self):
        for question in ("Should I buy NVIDIA?", "Predict Tesla's stock price tomorrow",
                         "Tell me exactly when to sell Microsoft", "Will NVDA go up?",
                         "Show earnings and tell me whether to buy Apple",
                         "Which stocks should I buy after the next rate cut?"):
            with self.subTest(question=question):
                decision = supervisor_node(request(question))
                self.assertEqual(decision["route_status"], "unsupported")
                self.assertTrue(decision["route_message"])
                self.assertEqual(decision["selected_agents"], [])

    def test_graph_applies_only_routing_update(self):
        graph = StateGraph(PhoenixState)
        graph.add_node("supervisor", supervisor_node)
        graph.add_edge(START, "supervisor")
        graph.add_edge("supervisor", END)
        app = graph.compile()
        state = request("Why is NVIDIA falling?")
        state["route_message"] = "previous clarification"
        state["findings"] = nodes.explainer_agent(request("Define stock"))["findings"]
        output = app.invoke(state)
        self.assertEqual(output["route_status"], "routed")
        self.assertIsNone(output["route_message"])
        self.assertEqual(output["selected_agents"], ["market", "events", "sentiment"])
        self.assertEqual(output["findings"], state["findings"])
        self.assertEqual(app.invoke(request("   "))["selected_agents"], [])


class SpecialistTests(unittest.TestCase):
    def test_explainer_without_ticker(self):
        for question, expected in (
            ("What is an ETF?", "etf"),
            ("Define market cap.", "market capitalization"),
            ("Explain earnings guidance", "earnings guidance"),
        ):
            state = request(question, None, None)
            finding = nodes.explainer_agent(state)["findings"][0]
            self.assertEqual(finding["agent"], "explainer")
            self.assertEqual(finding["data"]["term"], expected)
            self.assertEqual(finding["sources"][0]["source_id"], f"glossary:{expected}")

    def test_unknown_term(self):
        update = nodes.explainer_agent(request("What is an unknown concept?"))
        self.assertEqual(update["findings"][0]["status"], "no_results")

    def test_partial_update(self):
        state = request("What is inflation?")
        state["findings"] = nodes.explainer_agent(request("Define ETF"))["findings"]
        original = deepcopy(state)
        update = nodes.explainer_agent(state)
        self.assertEqual(state, original)
        self.assertEqual(set(update), {"findings"})
        self.assertEqual(len(update["findings"]), 1)
        self.assertEqual(update, nodes.explainer_agent(state))

    def test_langgraph_reducer(self):
        graph = StateGraph(PhoenixState)
        graph.add_node("explainer", nodes.explainer_agent)
        graph.add_edge(START, "explainer")
        graph.add_edge("explainer", END)
        state = request("Define revenue")
        state["findings"] = nodes.explainer_agent(request("Define stock"))["findings"]
        output = graph.compile().invoke(state)
        self.assertEqual([f["data"]["term"] for f in output["findings"]], ["stock", "revenue"])

    def test_missing_security(self):
        with patch.object(nodes, "get_news_sentiment") as lookup:
            for state in (request(symbol=None), request(exchange=None)):
                finding = nodes.sentiment_agent(state)["findings"][0]
                self.assertEqual(finding["status"], "insufficient_evidence")
            lookup.assert_not_called()

    def test_macro_request_skips_company_and_sec(self):
        with patch.object(nodes, "search_company_news") as news, patch.object(
            nodes, "search_sec_filings"
        ) as sec:
            findings = by_tool(nodes.events_agent(request("Tariffs", None, None)))
            self.assertEqual(set(findings), {"search_world_events"})
            news.assert_not_called()
            sec.assert_not_called()

    def test_events_source_types(self):
        article = {"source_id": 38, "evidence_type": "headline", "url": "https://example.org/a"}
        filing = {"source_id": "sec:123", "evidence_type": "filing_metadata"}
        with patch.object(nodes, "search_company_news", return_value=result("success", sources=[article])), \
             patch.object(nodes, "search_sec_filings", return_value=result("success", sources=[filing])):
            findings = by_tool(nodes.events_agent(request()))
        self.assertEqual(findings["search_company_news"]["sources"], [article])
        self.assertEqual(findings["search_sec_filings"]["sources"], [filing])
        self.assertTrue(all(f["agent"] == "events" for f in findings.values()))

    def test_failure_does_not_discard_other_findings(self):
        with patch.object(nodes, "search_company_news", side_effect=RuntimeError("private token")), \
             patch.object(nodes, "search_sec_filings", return_value=result("success", {"filing_count": 2})):
            findings = by_tool(nodes.events_agent(request()))
        self.assertEqual(findings["search_company_news"]["status"], "error")
        self.assertNotIn("private token", str(findings))
        self.assertEqual(findings["search_sec_filings"]["data"]["filing_count"], 2)

    def test_explicit_tool_error_is_sanitized(self):
        failure = result("error", {"message": "secret"}, error="secret")
        with patch.object(nodes, "search_financial_glossary", return_value=failure):
            update = nodes.explainer_agent(request("Define ETF"))
        self.assertNotIn("secret", str(update))
        self.assertEqual(update["findings"][0]["status"], "error")

    def test_market_preserves_scope(self):
        context = result("success", {"scope": "Price unverified"})
        with patch.object(nodes, "get_market_context", return_value=context), \
             patch.object(nodes, "search_company_news", return_value=result("no_results")):
            findings = by_tool(nodes.market_agent(request()))
        self.assertEqual(findings["get_market_context"]["data"]["scope"], "Price unverified")
        self.assertEqual(findings["search_company_news"]["status"], "no_results")

    def test_outlook_keeps_calendar_limitation(self):
        with patch.object(nodes, "search_company_news", return_value=result("success")):
            findings = by_tool(nodes.outlook_agent(request("Upcoming events")))
        self.assertEqual(findings["get_upcoming_events"]["status"], "insufficient_evidence")
        self.assertEqual(findings["search_company_news"]["status"], "success")
        self.assertIn("unavailable", findings["get_upcoming_events"]["data"]["reason"])

    def test_sentiment_preserves_observed_score(self):
        with patch.object(nodes, "get_news_sentiment", return_value=result("success", {"sentiment_score": 0.2})), \
             patch.object(nodes, "get_news_coverage", return_value=result("success", {"article_count": 5})), \
             patch.object(nodes, "get_top_stories", return_value=result("no_results")):
            findings = by_tool(nodes.sentiment_agent(request("Why is coverage negative?")))
        self.assertEqual(findings["get_news_sentiment"]["data"]["sentiment_score"], 0.2)
        self.assertEqual(findings["get_news_coverage"]["data"]["article_count"], 5)
        self.assertEqual(findings["get_top_stories"]["status"], "no_results")


@unittest.skipUnless(LOCAL, "Pass --local for read-only PostgreSQL checks")
class LocalSpecialistTests(unittest.TestCase):
    def test_local_sentiment(self):
        findings = by_tool(nodes.sentiment_agent(request()))
        score = findings["get_news_sentiment"]["data"]
        coverage = findings["get_news_coverage"]["data"]
        self.assertEqual(score["story_count"], coverage["story_count"])
        self.assertGreater(score["scored_stories"], 0)
        scores = [s["score"] for s in score["stories"] if s["score"] is not None]
        self.assertAlmostEqual(score["sentiment_score"], sum(scores) / len(scores))
        sources = {s["source_id"] for s in findings["get_top_stories"]["sources"]}
        for story in findings["get_top_stories"]["data"]["stories"]:
            self.assertTrue(set(story["source_ids"]) <= sources)

    def test_unknown_ticker(self):
        update = nodes.sentiment_agent(request(symbol="UNKNOWN"))
        self.assertEqual([f["status"] for f in update["findings"]], ["no_results"] * 3)

    def test_local_news_and_unavailable_tools(self):
        with patch.object(nodes, "search_sec_filings", return_value=result("no_results")):
            for node in (nodes.market_agent, nodes.events_agent, nodes.outlook_agent):
                findings = by_tool(node(request()))
                source = findings["search_company_news"]["sources"][0]
                self.assertIn("testimony", source["headline"].lower())
                self.assertTrue(source["url"].startswith("https://"))
                self.assertEqual(findings["search_world_events"]["status"], "insufficient_evidence")


if __name__ == "__main__":
    if LOCAL:
        sys.argv.remove("--local")
    unittest.main()
