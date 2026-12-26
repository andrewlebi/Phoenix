import re

from phoenix.tools._common import ToolResult, result, safe_tool, text


ACCOUNT_GUIDE = (
    "https://www.investor.gov/introduction-investing/general-resources/"
    "news-alerts/alerts-bulletins/investor-bulletins-43"
)
EDUCATION_LINKS = {
    "chart": ("TradingView · Time intervals", "https://www.tradingview.com/support/solutions/43000747934-time-intervals-how-much-market-activity-each-candle-shows/"),
    "candles": ("TradingView · Candlesticks", "https://www.tradingview.com/support/solutions/43000745269-introduction-to-candlestick-charts-and-patterns/"),
    "chart volume": ("TradingView · Volume", "https://www.tradingview.com/support/solutions/43000591617-volume/"),
    "moving average": ("TradingView · Moving average", "https://www.tradingview.com/support/solutions/43000696841-simple-moving-average/"),
    "vanguard": ("Vanguard", "https://investor.vanguard.com/client-benefits/mobile-apps"),
    "sofi": ("SoFi", "https://support.sofi.com/hc/en-us/articles/how-do-i-buy-and-sell-a-stock-on-the-sofi-app"),
    "robinhood": ("Robinhood", "https://robinhood.com/us/en/support/articles/investments-you-can-make-on-robinhood/"),
    "p/e ratio": ("Investor.gov · Price-earnings ratio",
                  "https://www.investor.gov/introduction-investing/investing-basics/glossary/price-earnings-pe-ratio"),
    "etf vs stock": ("Investor.gov · Exchange-traded funds",
                     "https://www.investor.gov/introduction-investing/investing-basics/glossary/exchange-traded-fund-etf"),
    "brokerage account": ("Investor.gov · Opening a brokerage account", ACCOUNT_GUIDE),
    "cash account": ("Investor.gov · Cash and margin accounts", ACCOUNT_GUIDE),
    "broker registration": ("FINRA BrokerCheck", "https://brokercheck.finra.org/"),
    "fidelity mobile": ("Fidelity Mobile", "https://www.fidelity.com/mobile/overview"),
    "schwab mobile": ("Schwab Mobile", "https://www.schwab.com/trading/mobile-trading-app"),
}


DEFINITIONS = {
    "chart": (
        "Read time along the bottom and price on the right. Hover over a point to inspect it. "
        "Try 1M below the chart to view a month, then D at the top for daily intervals. "
        "The range sets how far back you look, while the interval sets how much time each point covers. "
        "I can explain the controls but can’t see the live chart."
    ),
    "candles": (
        "Use the chart type menu to switch from a line to candlesticks. "
        "The body spans the opening and closing prices. The wicks reach the high and low. "
        "A candle opening at 100 and closing at 103 gained 3 during that interval."
    ),
    "chart volume": (
        "The volume bars show how many shares traded in each interval. "
        "Taller bars mean heavier trading. Volume alone doesn’t tell you which way price moved."
    ),
    "moving average": (
        "Open Indicators and search for Simple Moving Average. On a daily chart, a 20-period "
        "average smooths the last 20 trading days of prices. It lags sudden changes."
    ),
    "vanguard": "Vanguard offers a mobile investing app.",
    "sofi": "SoFi supports stock trading in its app.",
    "robinhood": "Robinhood offers stock and ETF trading.",
    "p/e ratio": (
        "The price-to-earnings (P/E) ratio divides a stock’s price by earnings per share. "
        "A share priced at 60 dollars with annual earnings of 3 dollars per share trades at 20 times earnings. "
        "A higher multiple alone doesn’t tell you whether a stock is overpriced."
    ),
    "etf vs stock": (
        "A stock gives you an ownership interest in one company. An ETF gives you a share of a fund "
        "that can hold many investments. Both trade on an exchange. For example, one company’s "
        "earnings can have a smaller effect on a broadly diversified ETF than on that company’s stock."
    ),
    "brokerage account": (
        "A brokerage account lets an investor place orders for stocks or ETFs through a broker. "
        "The usual process is to compare fees and account requirements, open an account, "
        "fund it and look up a security by its ticker."
    ),
    "cash account": (
        "A cash account requires full payment for purchases. A margin account allows borrowing "
        "from the broker, which can magnify losses."
    ),
    "broker registration": "In the U.S., FINRA BrokerCheck shows a brokerage firm's registration and disciplinary history.",
    "fidelity mobile": "Fidelity Mobile is one example of a U.S. brokerage app that supports stock trading.",
    "schwab mobile": "Schwab Mobile is another example with stock and ETF trading.",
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
    "p/e": "p/e ratio", "pe": "p/e ratio", "pe ratio": "p/e ratio",
    "price to earnings": "p/e ratio", "price to earnings ratio": "p/e ratio",
    "price earnings ratio": "p/e ratio",
    "stocks": "stock", "etfs": "etf", "exchange traded fund": "etf",
    "dividends": "dividend", "market cap": "market capitalization",
    "interest rates": "interest rate", "tariffs": "tariff", "sec filings": "sec filing",
}


def glossary_key(question: str) -> str:
    key = " ".join(question.casefold().replace("’", "'").replace("-", " ").split()).rstrip("?.!")
    key = re.sub(r"^what does (?:an? |the )?(.+?) (?:mean|stand for)$", r"\1", key)
    key = re.sub(r"^(?:hey |please )?(?:(?:can|could) you )?explain (?:an? |the )?", "", key)
    key = re.sub(r" (?:in simple terms|in plain english|like i'm (?:five|5)|for beginners|to me)$", "", key)
    key = re.sub(r"^whats ", "what is ", key)
    if re.fullmatch(r"(?:how (?:does|is) |compare |(?:what is |what's )?(?:the )?difference between )?"
                    r"(?:an? )?(etfs?|stocks?) (?:vs\.?|versus|and|differ from|different from|compare to) "
                    r"(?:an? )?(etfs?|stocks?)", key) and "stock" in key and "etf" in key:
        return "etf vs stock"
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
