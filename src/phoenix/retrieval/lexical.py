import psycopg
from psycopg.rows import dict_row


def lexical_search(
    conn: psycopg.Connection,
    query: str,
    symbol: str,
    exchange: str,
    limit: int = 5,
) -> list[dict]:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Limit must be an integer between 1 and 100")

    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            WITH candidates AS (
                SELECT a.id AS article_id, a.headline, a.publisher, a.url, a.published_at,
                       to_tsvector('english', a.headline) AS document
                FROM public.articles a
                JOIN public.article_tickers link ON link.article_id = a.id
                JOIN public.tickers t ON t.id = link.ticker_id
                WHERE t.symbol = %s AND t.exchange = %s
            )
            SELECT article_id, headline, publisher, url, published_at,
                   ts_rank_cd(document, terms) AS relevance
            FROM candidates
            CROSS JOIN websearch_to_tsquery('english', %s) AS search(terms)
            WHERE document @@ terms
            ORDER BY relevance DESC, article_id ASC
            LIMIT %s
            """,
            (symbol.strip().upper(), exchange.strip(), query.strip(), limit),
        )
        return cursor.fetchall()
