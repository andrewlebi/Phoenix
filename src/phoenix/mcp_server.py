from fastmcp import FastMCP

from phoenix.tools.company import search_company_news
from phoenix.tools.events import get_upcoming_events, search_sec_filings, search_world_events
from phoenix.tools.glossary import search_financial_glossary
from phoenix.tools.market import get_market_context
from phoenix.tools.sentiment import get_news_coverage, get_news_sentiment, get_top_stories


server = FastMCP("Phoenix", strict_input_validation=True, mask_error_details=True)

TOOLS = {
    search_company_news: "Search indexed headlines by query, stock symbol and exchange.",
    search_world_events: "Check for world event evidence. The feed is currently unavailable.",
    search_sec_filings: "Find recent SEC filing metadata and links for a supported stock symbol.",
    get_upcoming_events: "Check scheduled events. The calendar is currently unavailable.",
    search_financial_glossary: "Look up a financial term in the Phoenix glossary.",
    get_market_context: "Retrieve market-related headlines, without inferring price movements.",
    get_news_sentiment: "Summarize financial news tone across distinct stories.",
    get_news_coverage: "Report available news coverage for a symbol and exchange.",
    get_top_stories: "List distinct stories ranked by publisher and article coverage.",
}

for function, description in TOOLS.items():
    server.tool(function, description=description, annotations={"readOnlyHint": True})


if __name__ == "__main__":
    server.run(transport="stdio", show_banner=False)
