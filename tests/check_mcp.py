import unittest
from unittest.mock import patch

from fastmcp import Client

from phoenix.mcp_client import local_client
from phoenix.mcp_server import server
from phoenix.tools.glossary import search_financial_glossary


EXPECTED = {
    "search_company_news", "search_world_events", "search_sec_filings",
    "get_upcoming_events", "search_financial_glossary", "get_market_context",
    "get_news_sentiment", "get_news_coverage", "get_top_stories",
}


class MCPTests(unittest.IsolatedAsyncioTestCase):
    async def test_stdio_discovery_and_invocation(self):
        async with local_client() as client:
            tools = await client.list_tools()
            self.assertEqual({tool.name for tool in tools}, EXPECTED)
            self.assertEqual(len(tools), 9)
            for tool in tools:
                self.assertTrue(tool.description)
                self.assertTrue(tool.annotations.read_only_hint)
                self.assertFalse(tool.input_schema["additionalProperties"])
                self.assertEqual(set(tool.output_schema["required"]), {"status", "data", "sources", "error"})
            for term in ("dividend", "unknown term"):
                response = await client.call_tool("search_financial_glossary", {"term": term})
                self.assertEqual(response.structured_content, search_financial_glossary(term))
            blocked = await client.call_tool("execute_sql", {}, raise_on_error=False)
            self.assertTrue(blocked.is_error)

    async def test_invalid_arguments(self):
        async with Client(server) as client:
            for arguments in ({}, {"query": "news", "limit": "5"}, {"query": "news", "sql": ""}):
                response = await client.call_tool("search_world_events", arguments, raise_on_error=False)
                self.assertTrue(response.is_error)
            for arguments in ({"query": " "}, {"query": "news", "limit": 0}, {"query": "news", "limit": 101}):
                response = await client.call_tool("search_world_events", arguments)
                self.assertEqual(response.structured_content["status"], "error")

    async def test_unavailable_sources(self):
        async with Client(server) as client:
            for name, arguments in (
                ("search_world_events", {"query": "trade"}),
                ("get_upcoming_events", {}),
                ("search_sec_filings", {"symbol": "UNSUPPORTED"}),
            ):
                response = await client.call_tool(name, arguments)
                self.assertEqual(response.structured_content["status"], "insufficient_evidence")

    async def test_reader_failures_are_sanitized(self):
        async with Client(server) as client:
            with patch("phoenix.tools._common.connect", side_effect=RuntimeError("mock-private-data")):
                for name in ("search_company_news", "get_market_context", "get_news_sentiment",
                             "get_news_coverage", "get_top_stories"):
                    args = {"symbol": "NVDA", "exchange": "NASDAQ"}
                    if name == "search_company_news":
                        args["query"] = "chips"
                    response = await client.call_tool(name, args)
                    self.assertEqual(response.structured_content["status"], "error")
                    self.assertNotIn("mock-private-data", str(response))


if __name__ == "__main__":
    unittest.main()
