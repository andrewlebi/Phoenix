import psycopg


def get_ticker_id(conn: psycopg.Connection, symbol: str, exchange: str) -> int:
    row = conn.execute(
        "SELECT id FROM public.tickers WHERE symbol = %s AND exchange = %s AND is_active",
        (symbol.strip().upper(), exchange.strip()),
    ).fetchone()
    if row is None:
        raise ValueError(f"Unknown or inactive listing: {symbol} on {exchange}")
    return row[0]


def insert_article(conn: psycopg.Connection, article: dict) -> tuple[int, bool]:
    row = conn.execute(
        """
        INSERT INTO public.articles (headline, url, publisher, published_at)
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (url) DO NOTHING
        RETURNING id
        """,
        (article["headline"], article["url"], article["publisher"], article["published_at"]),
    ).fetchone()
    if row is not None:
        return row[0], True

    existing = conn.execute(
        "SELECT id FROM public.articles WHERE url = %s", (article["url"],)
    ).fetchone()
    if existing is None:
        raise RuntimeError("Conflicting article disappeared during ingestion")
    return existing[0], False


def link_article_ticker(conn: psycopg.Connection, article_id: int, ticker_id: int) -> bool:
    row = conn.execute(
        """
        INSERT INTO public.article_tickers (article_id, ticker_id)
        VALUES (%s, %s)
        ON CONFLICT (article_id, ticker_id) DO NOTHING
        RETURNING article_id
        """,
        (article_id, ticker_id),
    ).fetchone()
    return row is not None


def save_articles(
    conn: psycopg.Connection, symbol: str, exchange: str, articles: list[dict]
) -> dict[str, int]:
    stats = {"inserted": 0, "existing": 0, "links_created": 0}
    with conn.transaction():
        ticker_id = get_ticker_id(conn, symbol, exchange)
        for article in articles:
            article_id, inserted = insert_article(conn, article)
            stats["inserted" if inserted else "existing"] += 1
            if link_article_ticker(conn, article_id, ticker_id):
                stats["links_created"] += 1
    return stats
