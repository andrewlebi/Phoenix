from phoenix.retrieval.evidence import build_evidence
from phoenix.retrieval.lexical import lexical_search
from phoenix.tools._common import ToolResult, check_limit, reader, result, safe_tool, text


MARKET_TERMS = "stocks OR shares OR rally OR selloff OR sector OR index"


@safe_tool
def get_market_context(symbol: str, exchange: str, limit: int = 5) -> ToolResult:
    check_limit(limit)
    symbol, exchange = text(symbol, 24).upper(), text(exchange, 64)
    with reader() as conn:
        rows = lexical_search(conn, MARKET_TERMS, symbol, exchange, limit)
    sources = build_evidence([dict(row, rrf_score=None) for row in rows])
    return result(
        "success" if sources else "no_results",
        {"symbol": symbol, "scope": "Reported headlines only. Price moves and causes are unverified."},
        sources,
    )
