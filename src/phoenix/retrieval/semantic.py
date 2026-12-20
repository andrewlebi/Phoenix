from functools import cache

import numpy as np
import psycopg
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector
from psycopg.rows import dict_row

from phoenix.retrieval.embeddings import EMBEDDING_DIMENSIONS, MODEL_NAME


@cache
def load_embedding_model() -> TextEmbedding:
    return TextEmbedding(model_name=MODEL_NAME)


def embed_query(query: str) -> np.ndarray:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search query cannot be empty")
    vector = next(iter(load_embedding_model().query_embed(query.strip())))
    if vector.shape != (EMBEDDING_DIMENSIONS,) or not np.isfinite(vector).all() or not vector.any():
        raise ValueError("Expected a finite, nonzero query vector of the configured size")
    return vector


def semantic_search(
    conn: psycopg.Connection,
    query: str,
    symbol: str,
    exchange: str,
    limit: int = 5,
) -> list[dict]:
    if type(limit) is not int or not 1 <= limit <= 100:
        raise ValueError("Limit must be an integer between 1 and 100")

    vector = embed_query(query)
    register_vector(conn)
    with conn.cursor(row_factory=dict_row) as cursor:
        cursor.execute(
            """
            SELECT a.id AS article_id, a.headline, a.publisher, a.url, a.published_at,
                   1 - (a.embedding <=> %s) AS similarity
            FROM public.articles a
            JOIN public.article_tickers link ON link.article_id = a.id
            JOIN public.tickers t ON t.id = link.ticker_id
            WHERE t.symbol = %s AND t.exchange = %s
              AND a.embedding IS NOT NULL AND a.embedding_model = %s
            ORDER BY similarity DESC, a.id ASC
            LIMIT %s
            """,
            (vector, symbol.strip().upper(), exchange.strip(), MODEL_NAME, limit),
        )
        return cursor.fetchall()
