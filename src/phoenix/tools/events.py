import os

from phoenix.ingestion.sec import COMPANY_CIKS, fetch_submissions, parse_filings
from phoenix.tools._common import ToolResult, check_limit, result, safe_tool, text


@safe_tool
def search_world_events(query: str, limit: int = 5) -> ToolResult:
    text(query)
    check_limit(limit)
    return result("insufficient_evidence", {"reason": "World event feed unavailable."})


@safe_tool
def get_upcoming_events(symbol: str | None = None, limit: int = 5) -> ToolResult:
    if symbol is not None:
        text(symbol, 24)
    check_limit(limit)
    return result("insufficient_evidence", {"reason": "Event calendar unavailable."})


@safe_tool
def search_sec_filings(symbol: str, limit: int = 5) -> ToolResult:
    check_limit(limit)
    symbol = text(symbol, 24).upper()
    cik = COMPANY_CIKS.get(symbol)
    if not cik:
        return result("insufficient_evidence", {"reason": "No supported SEC identifier."})
    contact = os.environ.get("SEC_CONTACT_EMAIL")
    if not contact:
        return result("insufficient_evidence", {"reason": "SEC contact is not configured."})
    filings = parse_filings(fetch_submissions(cik, contact), limit)
    sources = [
        {
            **filing,
            "source_id": f"sec:{filing['accession_number']}",
            "publisher": "SEC EDGAR",
            "evidence_type": "filing_metadata",
        }
        for filing in filings
    ]
    return result(
        "success" if sources else "no_results",
        {"symbol": symbol, "filing_count": len(sources)},
        sources,
    )
