from itertools import combinations

import numpy as np
from fastembed import TextEmbedding
from pgvector.psycopg import register_vector

from phoenix.database.connection import connect
from phoenix.retrieval.embeddings import MODEL_NAME, generate_embeddings, get_pending_articles


def check_vector_storage() -> None:
    with connect("reader", local=True) as conn:
        register_vector(conn)
        if get_pending_articles(conn, limit=1):
            raise AssertionError("NVDA still has pending embeddings")
        rows = conn.execute(
            """
            SELECT a.id, a.headline, a.embedding, a.embedded_at
            FROM public.articles a
            JOIN public.article_tickers link ON link.article_id = a.id
            JOIN public.tickers t ON t.id = link.ticker_id
            WHERE t.symbol = 'NVDA' AND t.exchange = 'NASDAQ' AND t.is_active
              AND a.embedding_model = %s
            ORDER BY a.id
            LIMIT 6
            """,
            (MODEL_NAME,),
        ).fetchall()
        if len(rows) < 2 or any(row[3] is None for row in rows):
            raise AssertionError("Expected at least two timestamped NVDA embeddings")
        ids = [row[0] for row in rows]
        scores = conn.execute(
            """
            SELECT a.id, b.id, 1 - (a.embedding <=> b.embedding) AS similarity
            FROM public.articles a
            JOIN public.articles b ON a.id < b.id
            WHERE a.id = ANY(%s) AND b.id = ANY(%s)
            ORDER BY similarity DESC
            """,
            (ids, ids),
        ).fetchall()

    model = TextEmbedding(model_name=MODEL_NAME)
    fresh = generate_embeddings(model, [row[1] for row in rows])
    stored = {row[0]: row[2].to_numpy() for row in rows}
    np.testing.assert_allclose(np.stack(list(stored.values())), fresh, atol=1e-5)
    if {(a, b) for a, b, _ in scores} != set(combinations(ids, 2)):
        raise AssertionError("Missing article pairs")

    for left, right, similarity in scores:
        a, b = stored[left], stored[right]
        expected = np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))
        np.testing.assert_allclose(similarity, expected, atol=1e-6)
        print(f"{left} vs {right}: {similarity:.6f}")
    print(f"Verified {len(rows)} vectors and {len(scores)} cosine similarities")


if __name__ == "__main__":
    check_vector_storage()
