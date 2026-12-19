import sys
import unittest
from datetime import UTC, datetime, timedelta

import numpy as np

from phoenix.retrieval.clustering import Article, cluster_articles, is_same_story


NOW = datetime(2026, 1, 1, tzinfo=UTC)
A = np.array([1.0, 0.0])
B = np.array([0.92, 0.39])
C = np.array([0.7, 0.71])


def groups(articles: list[Article]) -> list[list[int]]:
    return [[a.id for a in story] for story in cluster_articles(articles)]


class ClusteringTests(unittest.TestCase):
    def test_identical(self):
        self.assertTrue(is_same_story(A, A, NOW, NOW + timedelta(hours=1)))

    def test_unrelated(self):
        self.assertFalse(is_same_story(A, C, NOW, NOW))

    def test_different_quarters(self):
        self.assertFalse(is_same_story(A, A, NOW, NOW + timedelta(days=90)))

    def test_window_boundary(self):
        end = NOW + timedelta(hours=48)
        self.assertTrue(is_same_story(A, A, end, NOW))
        self.assertFalse(is_same_story(A, A, NOW, end + timedelta(seconds=1)))

    def test_similarity_boundary(self):
        a = np.array([1., 0., 0., 0., 0.])
        b = np.array([17., 10., 3., 1., 1.])
        self.assertTrue(is_same_story(a, b, NOW, NOW))
        b[0] -= 0.001
        self.assertFalse(is_same_story(a, b, NOW, NOW))

    def test_missing_dates(self):
        rows = [Article(1, None, A), Article(2, NOW, A), Article(3, None, A)]
        self.assertEqual(groups(rows), [[2], [1], [3]])

    def test_fixed_representative(self):
        self.assertTrue(is_same_story(B, C, NOW, NOW))
        rows = [Article(1, NOW, A), Article(2, NOW, B), Article(3, NOW, C)]
        self.assertEqual(groups(rows), [[1, 2], [3]])
        self.assertEqual(groups(rows[::-1]), groups(rows))

    def test_best_match(self):
        rows = [Article(1, NOW, A), Article(2, NOW, C), Article(3, NOW, B)]
        self.assertEqual(groups(rows), [[1], [2, 3]])

    def test_preserve_articles(self):
        rows = [Article(i, NOW, A) for i in range(5)]
        self.assertEqual(cluster_articles(rows), [rows])

    def test_empty(self):
        self.assertEqual(cluster_articles([]), [])

    def test_zero_vector(self):
        with self.assertRaises(ValueError):
            is_same_story(A, np.zeros(2), NOW, NOW)


def check_local() -> None:
    from fastembed import TextEmbedding
    from pgvector.psycopg import register_vector

    from phoenix.database.connection import connect
    from phoenix.retrieval.embeddings import MODEL_NAME, generate_embeddings

    model = TextEmbedding(model_name=MODEL_NAME)
    first, second = generate_embeddings(model, [
        "The Federal Reserve increases interest rates by 25 basis points.",
        "The Fed announces a quarter-point interest rate hike.",
    ])
    if not is_same_story(first, second, NOW, NOW):
        raise AssertionError("Expected the two Fed paraphrases to match")
    print("BGE paraphrase check passed")

    with connect("reader", local=True) as conn:
        register_vector(conn)
        rows = conn.execute(
            """
            SELECT a.id, a.published_at, a.embedding
            FROM public.articles a
            JOIN public.article_tickers link ON link.article_id = a.id
            JOIN public.tickers t ON t.id = link.ticker_id
            WHERE t.symbol = 'NVDA' AND t.exchange = 'NASDAQ'
              AND a.embedding_model = %s AND a.embedding IS NOT NULL
            ORDER BY a.id
            LIMIT 6
            """,
            (MODEL_NAME,),
        ).fetchall()
    articles = [Article(i, date, vector.to_numpy()) for i, date, vector in rows]
    result = groups(articles)
    if len(rows) != 6 or sorted(i for story in result for i in story) != [a.id for a in articles]:
        raise AssertionError("Expected all six NVDA articles exactly once")
    if result != groups(articles[::-1]):
        raise AssertionError("Input order changed the groups")
    print(f"{len(articles)} NVDA articles, {len(result)} stories: {result}")


if __name__ == "__main__":
    local = "--local" in sys.argv
    if local:
        sys.argv.remove("--local")
    run = unittest.main(exit=False)
    if not run.result.wasSuccessful():
        sys.exit(1)
    if local:
        check_local()
