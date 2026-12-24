import asyncio
import sys
from pathlib import Path

from fastmcp import Client
from fastmcp.client.transports import StdioTransport


def local_client() -> Client:
    transport = StdioTransport(
        command=sys.executable,
        args=["-B", "-m", "phoenix.mcp_server"],
        cwd=str(Path(__file__).resolve().parents[1]),
        keep_alive=False,
    )
    return Client(transport, timeout=30)


async def demo() -> None:
    async with local_client() as client:
        tools = await client.list_tools()
        print(f"Discovered {len(tools)} tools")
        for tool in sorted(tools, key=lambda item: item.name):
            print(tool.name, "-", tool.description)
        result = await client.call_tool("search_financial_glossary", {"term": "dividend"})
        payload = result.structured_content
        if not payload or payload.get("status") != "success":
            raise RuntimeError("No glossary definition returned.")
        print("Dividend -", payload["data"]["definition"])


if __name__ == "__main__":
    asyncio.run(demo())
