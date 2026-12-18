import numpy as np
import psycopg

from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

from phoenix.database.connection import connect


MODEL_NAME = "BAAI/bge-small-en-v1.5"
EMBEDDING_DIMENSIONS = 384


def generate_embeddings(model: TextEmbedding, headlines: list[str]) -> np.ndarray:
    if not headlines:
        return np.empty((0, EMBEDDING_DIMENSIONS), dtype=np.float32)
    vectors = np.asarray(list(model.embed(headlines)), dtype=np.float32)
    if vectors.shape != (len(headlines), EMBEDDING_DIMENSIONS):
        raise ValueError("Expected one 384-dimensional vector per headline")
    if not np.isfinite(vectors).all() or np.any(np.linalg.norm(vectors, axis=1) == 0):
        raise ValueError("Cosine similarity requires finite, nonzero vectors")
    return vectors


def get_pending_articles(
    conn: psycopg.Connection, limit: int = 100, *,
    symbol: str = "NVDA", exchange: str = "NASDAQ",
) -> list[tuple[int, str]]:
    if limit <= 0:
        raise ValueError("Limit must be positive")
    return conn.execute(
        """
        SELECT a.id, a.headline
        FROM public.articles a
        JOIN public.article_tickers link ON link.article_id = a.id
        JOIN public.tickers t ON t.id = link.ticker_id
        WHERE t.symbol = %s AND t.exchange = %s AND t.is_active
          AND (a.embedding IS NULL OR a.embedding_model IS DISTINCT FROM %s)
        ORDER BY a.id
        LIMIT %s
        """,
        (symbol.strip().upper(), exchange.strip(), MODEL_NAME, limit),
    ).fetchall()


def save_embeddings(
    conn: psycopg.Connection, articles: list[tuple[int, str]], vectors: np.ndarray
) -> int:
    if vectors.shape != (len(articles), EMBEDDING_DIMENSIONS):
        raise ValueError("Article count or vector dimension mismatch")
    saved = 0
    with conn.transaction():
        for (article_id, headline), vector in zip(articles, vectors, strict=True):
            result = conn.execute(
                """
                UPDATE public.articles
                SET embedding = %s, embedding_model = %s, embedded_at = NOW()
                WHERE id = %s AND headline = %s
                  AND (embedding IS NULL OR embedding_model IS DISTINCT FROM %s)
                """,
                (vector, MODEL_NAME, article_id, headline, MODEL_NAME),
            )
            saved += result.rowcount
    return saved


def embed_pending_articles(
    symbol: str = "NVDA", exchange: str = "NASDAQ", limit: int = 100
) -> dict[str, int]:
    with connect("reader", local=True) as conn:
        articles = get_pending_articles(conn, limit, symbol=symbol, exchange=exchange)

    if not articles:
        return {"pending": 0, "generated": 0, "stored": 0}

    model = TextEmbedding(model_name=MODEL_NAME)
    vectors = generate_embeddings(model, [headline for _, headline in articles])

    with connect("writer", local=True) as conn:
        identity = conn.execute("SELECT current_database(), current_user").fetchone()
        if identity != ("phoenix_test", "phoenix_writer"):
            raise RuntimeError("Expected the local phoenix_test writer")
        register_vector(conn)
        stored = save_embeddings(conn, articles, vectors)
    return {"pending": len(articles), "generated": len(vectors), "stored": stored}


if __name__ == "__main__":
    print(embed_pending_articles())

