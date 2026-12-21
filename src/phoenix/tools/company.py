from phoenix.retrieval.evidence import build_evidence
from phoenix.retrieval.hybrid import hybrid_search
from phoenix.tools._common import ToolResult, check_limit, reader, result, safe_tool, text


@safe_tool
def search_company_news(query: str, symbol: str, exchange: str, limit: int = 5) -> ToolResult:
    check_limit(limit)
    query = text(query)
    symbol, exchange = text(symbol, 24).upper(), text(exchange, 64)
    with reader() as conn:
        rows = hybrid_search(conn, query, symbol, exchange, limit)
    sources = build_evidence(rows)
    return result(
        "success" if sources else "no_results",
        {"symbol": symbol, "article_count": len(sources), "scope": "candidate headlines"},
        sources,
    )
