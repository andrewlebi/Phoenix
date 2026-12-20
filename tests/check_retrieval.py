import unittest

from phoenix.database.connection import connect
from phoenix.retrieval.lexical import lexical_search
from phoenix.retrieval.semantic import semantic_search


class LexicalSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = connect("reader", local=True)
        cls.addClassCleanup(cls.conn.close)
        cls.conn.execute("SET TRANSACTION READ ONLY")

    def search(self, query, limit=5):
        return lexical_search(self.conn, query, "NVDA", "NASDAQ", limit)

    def test_keyword_and_citation_fields(self):
        results = self.search("NVIDIA")
        self.assertTrue(results)
        self.assertLessEqual(len(results), 5)
        for row in results:
            self.assertIn("nvidia", row["headline"].lower())
            self.assertTrue(row["publisher"])
            self.assertTrue(row["url"].startswith(("http://", "https://")))
            self.assertIn("published_at", row)
            self.assertGreater(row["relevance"], 0)

    def test_multiple_terms(self):
        results = self.search("NVIDIA chip")
        self.assertTrue(results)
        self.assertLess(len(results), len(self.search("NVIDIA", 100)))
        for row in results:
            self.assertIn("chip", row["headline"].lower())
            self.assertIn("nvidia", row["headline"].lower())

    def test_unknown_keyword(self):
        self.assertEqual(self.search("zzzxqnomatch"), [])

    def test_empty_query(self):
        for query in ("", "   "):
            with self.assertRaises(ValueError):
                self.search(query)

    def test_unknown_ticker(self):
        self.assertEqual(lexical_search(self.conn, "NVIDIA", "UNKNOWN", "NASDAQ"), [])

    def test_wrong_exchange(self):
        self.assertEqual(lexical_search(self.conn, "NVIDIA", "NVDA", "NYSE"), [])

    def test_limit(self):
        self.assertEqual(len(self.search("NVIDIA", 2)), 2)

    def test_invalid_limit(self):
        for limit in (-1, 0, 101, True, 2.5):
            with self.assertRaises(ValueError):
                self.search("NVIDIA", limit)

    def test_ranking_and_ties(self):
        results = self.search("NVIDIA OR chip", 100)
        scores = {row["relevance"] for row in results}
        self.assertGreater(len(scores), 1)
        self.assertLess(len(scores), len(results))
        expected = sorted(results, key=lambda r: (-r["relevance"], r["article_id"]))
        self.assertEqual(results, expected)
        self.assertEqual(results, self.search("NVIDIA OR chip", 100))


class SemanticSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.conn = connect("reader", local=True)
        cls.addClassCleanup(cls.conn.close)
        cls.conn.execute("SET TRANSACTION READ ONLY")

    def search(self, query, limit=5):
        return semantic_search(self.conn, query, "NVDA", "NASDAQ", limit)

    def test_ranking_and_citations(self):
        rows = self.search("chip exports")
        self.assertTrue(rows)
        self.assertLessEqual(len(rows), 5)
        self.assertEqual(rows, sorted(rows, key=lambda r: (-r["similarity"], r["article_id"])))
        for row in rows:
            self.assertTrue(row["url"].startswith(("https://", "http://")))
            self.assertTrue(row["publisher"] and row["headline"])
            self.assertIn("published_at", row)
            self.assertTrue(-1 <= row["similarity"] <= 1)

    def test_identical_headline(self):
        headline = self.search("chip exports")[0]["headline"]
        match = self.search(headline, 1)[0]
        self.assertEqual(match["headline"], headline)
        self.assertAlmostEqual(match["similarity"], 1.0, places=5)

    def test_repeatable_ranking(self):
        self.assertEqual(self.search("chip exports"), self.search("chip exports"))

    def test_unknown_ticker(self):
        self.assertEqual(semantic_search(self.conn, "chips", "UNKNOWN", "NASDAQ"), [])

    def test_wrong_exchange(self):
        self.assertEqual(semantic_search(self.conn, "chips", "NVDA", "NYSE"), [])

    def test_empty_query(self):
        for query in ("", "   "):
            with self.assertRaises(ValueError):
                self.search(query)

    def test_invalid_limit(self):
        for limit in (-1, 0, 101, True, 2.5):
            with self.assertRaises(ValueError):
                self.search("NVIDIA", limit)

    def test_limit(self):
        self.assertEqual(self.search("AI", 2), self.search("AI")[:2])

    def test_embedding_filters(self):
        with connect("writer", local=True) as conn, conn.transaction(force_rollback=True):
            identity = conn.execute("SELECT current_database(), current_user").fetchone()
            if identity != ("phoenix_test", "phoenix_writer"):
                raise RuntimeError("Expected the local test writer")
            rows = semantic_search(conn, "chips", "NVDA", "NASDAQ")
            self.assertGreaterEqual(len(rows), 3)
            first, second = rows[:2]
            conn.execute(
                "UPDATE public.articles SET embedding = NULL WHERE id = %s",
                (first["article_id"],),
            )
            conn.execute(
                "UPDATE public.articles SET embedding_model = 'other' WHERE id = %s",
                (second["article_id"],),
            )
            filtered = semantic_search(conn, "chips", "NVDA", "NASDAQ")
            ids = {row["article_id"] for row in filtered}
            self.assertNotIn(first["article_id"], ids)
            self.assertNotIn(second["article_id"], ids)
            self.assertEqual(filtered[0], rows[2])
        self.assertEqual(self.search("chips"), rows)


if __name__ == "__main__":
    unittest.main()
