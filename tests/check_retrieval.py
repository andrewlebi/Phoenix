import unittest

from phoenix.database.connection import connect
from phoenix.retrieval.evidence import build_evidence, resolve_citations, validate_citations
from phoenix.retrieval.hybrid import hybrid_search, reciprocal_rank_fusion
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


class FusionTests(unittest.TestCase):
    def setUp(self):
        self.a = {"article_id": 1, "headline": "A", "url": "https://example.org/a"}
        self.b = {"article_id": 2, "headline": "B"}
        self.c = {"article_id": 3, "headline": "C"}

    def test_overlap_and_single_source(self):
        rows = reciprocal_rank_fusion([self.a, self.b], [self.b, self.c])
        self.assertEqual([r["article_id"] for r in rows], [2, 1, 3])
        self.assertAlmostEqual(rows[0]["rrf_score"], 1 / 62 + 1 / 61)
        self.assertEqual((rows[0]["lexical_rank"], rows[0]["semantic_rank"]), (2, 1))
        self.assertAlmostEqual(rows[1]["rrf_score"], 1 / 61)
        self.assertIsNone(rows[1]["semantic_rank"])
        self.assertIsNone(rows[2]["lexical_rank"])

    def test_no_double_vote_within_one_list(self):
        rows = reciprocal_rank_fusion([self.a, self.a], [self.a])
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["rrf_score"], 2 / 61)

    def test_missing_list(self):
        for lists in (([], [self.b, self.a]), ([self.b, self.a], [])):
            self.assertEqual([r["article_id"] for r in reciprocal_rank_fusion(*lists)], [2, 1])
        self.assertEqual(reciprocal_rank_fusion([], []), [])

    def test_tie_breaker(self):
        rows = reciprocal_rank_fusion([self.b, self.a], [self.a, self.b])
        self.assertEqual([r["article_id"] for r in rows], [1, 2])

    def test_invalid_parameters(self):
        for value in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                reciprocal_rank_fusion([], [], k=value)
            with self.assertRaises(ValueError):
                reciprocal_rank_fusion([], [], limit=value)

    def test_limit_after_fusion(self):
        rows = reciprocal_rank_fusion([self.a, self.b], [self.c, self.b], k=10, limit=1)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["article_id"], 2)
        self.assertAlmostEqual(rows[0]["rrf_score"], 2 / 12)

    def test_metadata_and_repeatability(self):
        lexical = [dict(self.a, relevance=0.1)]
        semantic = [dict(self.a, similarity=0.7)]
        rows = reciprocal_rank_fusion(lexical, semantic)
        self.assertEqual(rows, reciprocal_rank_fusion(lexical, semantic))
        self.assertNotIn("rrf_score", lexical[0])
        self.assertEqual(rows[0]["url"], self.a["url"])
        self.assertEqual(rows[0]["similarity"], 0.7)
        self.assertEqual(rows[0]["relevance"], 0.1)


class HybridSearchTests(unittest.TestCase):
    def test_local_rankings(self):
        with connect("reader", local=True) as conn:
            conn.execute("SET TRANSACTION READ ONLY")
            for query in ("NVIDIA chip", "chip exports", "Senate testimony"):
                args = (conn, query, "NVDA", "NASDAQ")
                lexical = lexical_search(*args, limit=6)
                semantic = semantic_search(*args, limit=6)
                rows = hybrid_search(*args, limit=3)
                self.assertEqual(rows, reciprocal_rank_fusion(lexical, semantic, limit=3))
                self.assertEqual(len({r["article_id"] for r in rows}), 3)
                evidence = build_evidence(rows)
                ids = [row["article_id"] for row in rows]
                self.assertEqual(resolve_citations(ids, evidence), evidence)
                for row in evidence:
                    source = conn.execute(
                        "SELECT headline, url, publisher, published_at FROM public.articles WHERE id = %s",
                        (row["source_id"],),
                    ).fetchone()
                    metadata = (row["headline"], row["url"], row["publisher"], row["published_at"])
                    self.assertEqual(source, metadata)

    def test_existing_article_outside_current_results(self):
        with connect("reader", local=True) as conn:
            rows = hybrid_search(conn, "Senate testimony", "NVDA", "NASDAQ", limit=2)
            evidence = build_evidence(rows[:1])
            self.assertFalse(validate_citations([rows[1]["article_id"]], evidence))


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        self.row = {
            "article_id": 1,
            "headline": "Committee requests testimony",
            "publisher": "Example News",
            "url": "https://example.org/article?id=1",
            "published_at": "2026-12-17T12:00:00Z",
            "rrf_score": 0.03,
        }
        self.evidence = build_evidence([
            self.row,
            dict(self.row, article_id=2, url="https://example.org/article?id=2"),
        ])

    def test_valid_citations(self):
        self.assertTrue(validate_citations([1, 2], self.evidence))

    def test_fabricated_and_mixed_citations(self):
        for ids in ([42], [1, 42]):
            self.assertFalse(validate_citations(ids, self.evidence))
            with self.assertRaises(ValueError):
                resolve_citations(ids, self.evidence)

    def test_malformed_ids(self):
        for ids in ([True], [1.0], ["1"], [None], [[]]):
            self.assertFalse(validate_citations(ids, self.evidence))

    def test_no_evidence(self):
        self.assertEqual(build_evidence([]), [])
        self.assertFalse(validate_citations([1], []))
        self.assertFalse(validate_citations([], self.evidence))
        with self.assertRaises(ValueError):
            resolve_citations([], [])

    def test_deduplicate_in_citation_order(self):
        self.assertEqual(resolve_citations([2, 1, 2], self.evidence), self.evidence[::-1])

    def test_missing_source_fields(self):
        for field in ("url", "publisher", "headline", "article_id"):
            row = self.row.copy()
            del row[field]
            with self.assertRaises(ValueError):
                build_evidence([row])

    def test_invalid_urls(self):
        for url in ("javascript:alert(1)", "ftp://example.org", "https://", "https://bad host",
                    "https://user:pass@example.org", "https://example.org:99999"):
            with self.assertRaises(ValueError):
                build_evidence([dict(self.row, url=url)])

    def test_duplicate_source_ids(self):
        with self.assertRaises(ValueError):
            build_evidence([self.row, self.row])

    def test_missing_date(self):
        row = self.row.copy()
        del row["published_at"]
        self.assertIsNone(build_evidence([row])[0]["published_at"])

    def test_headline_only(self):
        source = self.evidence[0]
        self.assertEqual(source["evidence_type"], "headline")
        self.assertEqual(source["rrf_score"], self.row["rrf_score"])
        self.assertEqual(source["published_at"], self.row["published_at"])

    def test_repeatable_resolution(self):
        result = resolve_citations([1], self.evidence)
        result[0]["url"] = "https://example.org/changed"
        self.assertEqual(resolve_citations([1], self.evidence)[0]["url"], self.row["url"])


if __name__ == "__main__":
    unittest.main()
