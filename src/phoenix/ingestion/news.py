import os
from datetime import datetime
from pprint import pprint

import httpx
from dotenv import load_dotenv

SEARCH_QUERIES = {
    "NVDA": "NVIDIA",
    "MSFT": "Microsoft",
    "AAPL": "Apple Inc",
    "JPM": "JPMorgan Chase",
    "SPY": "SPDR S&P 500 ETF",
    "QQQ": "Invesco QQQ",
}


def get_search_query(symbol: str) -> str:
    symbol = symbol.strip().upper()
    if symbol not in SEARCH_QUERIES:
        raise ValueError(f"Unsupported ticker: {symbol}")
    return SEARCH_QUERIES[symbol]


def fetch_news(
    query: str, api_key: str, limit: int = 5, *,
    start: datetime | None = None, end: datetime | None = None, page: int = 1,
) -> dict:
    query = query.strip()
    api_key = api_key.strip()
    if not query:
        raise ValueError("GNews search query cannot be empty")
    if not api_key:
        raise ValueError("GNEWS_API_KEY cannot be empty")
    if type(limit) is not int or not 1 <= limit <= 10:
        raise ValueError("GNews limit must be an integer from 1 to 10")

    params = {"q": query, "lang": "en", "max": limit, "sortby": "publishedAt", "page": page}
    if start is not None:
        params["from"] = start.isoformat()
    if end is not None:
        params["to"] = end.isoformat()
    response = httpx.get(
        "https://gnews.io/api/v4/search",
        headers={"X-Api-Key": api_key},
        params=params,
        timeout=30,
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Expected a JSON object from GNews")
    return data


def parse_articles(data: dict) -> list[dict]:
    if not isinstance(data, dict) or not isinstance(data.get("articles"), list):
        raise ValueError("Expected a list of GNews articles")

    records = []
    for index, article in enumerate(data["articles"]):
        if not isinstance(article, dict):
            raise ValueError(f"Expected an object at articles[{index}]")

        source = article.get("source")
        if not isinstance(source, dict):
            raise ValueError(f"Missing or invalid source at articles[{index}]")

        record = {
            "headline": article.get("title"),
            "url": article.get("url"),
            "publisher": source.get("name"),
        }
        for field, value in record.items():
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"Missing or invalid {field} at articles[{index}]")

        published_at = article.get("publishedAt")
        if published_at is not None and not isinstance(published_at, str):
            raise ValueError(f"Invalid publishedAt at articles[{index}]")
        record["published_at"] = published_at
        records.append(record)

    return records


if __name__ == "__main__":
    load_dotenv()
    query = get_search_query(input("Ticker: "))
    data = fetch_news(query, os.environ["GNEWS_API_KEY"])
    pprint(parse_articles(data))
