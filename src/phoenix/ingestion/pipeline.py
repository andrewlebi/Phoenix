import os
import re
from datetime import datetime, timedelta, timezone
from pprint import pprint
from time import sleep

import httpx
import psycopg
from dotenv import load_dotenv

from phoenix.database.connection import connect
from phoenix.ingestion.cleaning import clean_article
from phoenix.ingestion.news import fetch_news, get_search_query, parse_articles
from phoenix.ingestion.persistence import get_ticker_id, save_articles

DELAY = timedelta(hours=12, minutes=1)
WINDOW = timedelta(minutes=15)
OVERLAP = timedelta(minutes=2)
MAX_PAGES = 5


def fetch_window(
    query: str, api_key: str, start: datetime, end: datetime, limit: int
) -> list[dict]:
    articles = []
    expected = None
    seen = set()
    for page in range(1, MAX_PAGES + 1):
        if page > 1:
            sleep(1.1)
        try:
            data = fetch_news(query, api_key, limit, start=start, end=end, page=page)
        except httpx.TransportError:
            sleep(2)
            data = fetch_news(query, api_key, limit, start=start, end=end, page=page)

        total = data.get("totalArticles")
        if type(total) is not int or total < 0:
            raise ValueError("Invalid GNews result count")
        if total > limit * MAX_PAGES:
            raise RuntimeError("Window exceeds page budget. Shorten WINDOW or increase limit up to 10.")
        if expected is not None and total != expected:
            raise RuntimeError("GNews result count changed during pagination")
        expected = total
        batch = parse_articles(data)
        if len(batch) != min(limit, total - len(articles)):
            raise RuntimeError("Incomplete or inconsistent GNews page")
        for article in batch:
            if article["url"] in seen:
                raise RuntimeError("Repeated GNews result during pagination")
            seen.add(article["url"])
            articles.append(clean_article(article))
        if len(articles) == total:
            return articles
    raise RuntimeError("Incomplete GNews window")


def check_local_writer(conn: psycopg.Connection) -> None:
    identity = conn.execute("SELECT current_database(), current_user").fetchone()
    if identity != ("phoenix_test", "phoenix_writer"):
        raise RuntimeError("Expected the local phoenix_test writer")


def ingest_news(
    symbol: str, exchange: str, api_key: str, limit: int = 5
) -> dict[str, int]:
    query = get_search_query(symbol)
    with connect("writer", local=True) as conn:
        check_local_writer(conn)
        ticker_id = get_ticker_id(conn, symbol, exchange)
        row = conn.execute(
            "SELECT processed_through FROM public.gnews_checkpoints "
            "WHERE ticker_id = %s AND query = %s",
            (ticker_id, query),
        ).fetchone()

    cutoff = datetime.now(timezone.utc).replace(microsecond=0) - DELAY
    previous = row[0] if row else cutoff - WINDOW
    if previous >= cutoff:
        return dict(retrieved=0, skipped=0, inserted=0, existing=0, links_created=0)
    start = previous - OVERLAP if row else previous
    end = min(cutoff, previous + WINDOW)
    articles = fetch_window(query, api_key, start, end, limit)
    pattern = re.compile(r"\b" + re.escape(query) + r"\b", re.IGNORECASE)
    matches = [item for item in articles if pattern.search(item["headline"])]

    with connect("writer", local=True) as conn:
        with conn.transaction():
            check_local_writer(conn)
            if get_ticker_id(conn, symbol, exchange) != ticker_id:
                raise RuntimeError("Ticker changed during retrieval")
            stats = save_articles(conn, symbol, exchange, matches)
            conn.execute(
                """
                INSERT INTO public.gnews_checkpoints (ticker_id, query, processed_through)
                VALUES (%s, %s, %s)
                ON CONFLICT (ticker_id, query) DO UPDATE
                SET processed_through = GREATEST(gnews_checkpoints.processed_through,
                                                EXCLUDED.processed_through)
                """,
                (ticker_id, query, end),
            )
    return {"retrieved": len(articles), "skipped": len(articles) - len(matches), **stats}


if __name__ == "__main__":
    load_dotenv()
    symbol = input("Ticker: ")
    exchange = input("Exchange (NASDAQ, NYSE or NYSE Arca): ")
    pprint(ingest_news(symbol, exchange, os.environ["GNEWS_API_KEY"]))
