import re

from phoenix.tools._common import ToolResult, result, safe_tool, text


DEFINITIONS = {
    "stock": "A security representing an ownership interest in a company.",
    "etf": "An exchange-traded fund pools investments and trades on an exchange in shares.",
    "dividend": "A distribution a company or fund makes to its shareholders.",
    "earnings": "A company's profit or loss over a reporting period.",
    "revenue": "Income from sales or services before deducting expenses.",
    "market capitalization": "Share price multiplied by the number of outstanding shares.",
    "inflation": "An increase in the general level of prices over time.",
    "interest rate": "The cost of borrowing or return on lending, expressed as a percentage.",
    "tariff": "A tax on imported goods.",
    "earnings guidance": "Management's estimate of future earnings, which may change.",
    "sec filing": "A document submitted to the US Securities and Exchange Commission.",
    "10-q": "Form 10-Q is a quarterly report with financial statements and management discussion.",
    "10-k": "Form 10-K is an annual report with audited financial statements and business risks.",
    "8-k": "Form 8-K is a current report about a significant company event.",
    "dividend frequency": "Dividends may be quarterly, monthly, annual or irregular. Payments are not guaranteed.",
    "news sentiment score": "Phoenix averages headline scores within each story, then averages scored stories equally.",
    "bullish": "Expecting prices to rise.",
    "bearish": "Expecting prices to fall.",
}

ALIASES = {
    "stocks": "stock", "etfs": "etf", "exchange traded fund": "etf",
    "dividends": "dividend", "market cap": "market capitalization",
    "interest rates": "interest rate", "tariffs": "tariff", "sec filings": "sec filing",
}


def glossary_key(question: str) -> str:
    key = " ".join(question.casefold().replace("’", "'").replace("-", " ").split()).rstrip("?.!")
    key = re.sub(r"^what does (.+) mean$", r"\1", key)
    key = re.sub(r"^(?:what is|what's|what are|define|explain) (?:an? |the )?", "", key)
    if key.removeprefix("form ") in ("10 q", "10 k", "8 k"):
        return key.removeprefix("form ").replace(" ", "-")
    return ALIASES.get(key, key)


@safe_tool
def search_financial_glossary(term: str) -> ToolResult:
    key = glossary_key(text(term, 100))
    if key not in DEFINITIONS:
        return result("no_results")
    return result(
        "success",
        {"term": key, "definition": DEFINITIONS[key]},
        [{"source_id": f"glossary:{key}", "publisher": "Phoenix", "evidence_type": "glossary"}],
    )
