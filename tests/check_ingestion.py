import unittest
from contextlib import nullcontext
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from uuid import uuid4

import httpx

from phoenix.database.connection import connect
from phoenix.ingestion import pipeline
from phoenix.ingestion.news import fetch_news, parse_articles
from phoenix.ingestion.cleaning import clean_article
from phoenix.ingestion.persistence import save_articles


def sample(name: str = "NVIDIA and Microsoft announce partnership") -> dict:
    return {
        "title": name,
        "url": f"https://example.com/{uuid4().hex}",
        "source": {"name": "Test News"},
        "publishedAt": "2026-12-17T10:31:09-05:00",
    }


def page(*items: dict, total: int | None = None) -> dict:
    return {"totalArticles": len(items) if total is None else total, "articles": list(items)}


class WindowTests(unittest.TestCase):
    @patch("phoenix.ingestion.news.httpx.get")
    def test_gnews_adapter(self, get):
        get.return_value = httpx.Response(200, request=httpx.Request("GET", "https://example.com"),
                                          json=page(sample()))
        records = parse_articles(fetch_news("NVIDIA", "test-only"))
        self.assertEqual(records[0]["publisher"], "Test News")
        self.assertEqual(get.call_args.kwargs["headers"]["X-Api-Key"], "test-only")

    def setUp(self):
        self.fetch = self.enterContext(patch.object(pipeline, "fetch_news"))
        self.enterContext(patch.object(pipeline, "sleep"))

    def fetch_window(self):
        end = datetime.now(timezone.utc)
        return pipeline.fetch_window("NVIDIA", "test", end - pipeline.WINDOW, end, 1)

    def test_pagination(self):
        self.fetch.side_effect = [page(sample(), total=2), page(sample(), total=2)]
        self.assertEqual(len(self.fetch_window()), 2)
        self.assertEqual([call.kwargs["page"] for call in self.fetch.call_args_list], [1, 2])

    def test_incomplete_page(self):
        self.fetch.return_value = page(total=1)
        with self.assertRaises(RuntimeError):
            self.fetch_window()

    def test_empty_window(self):
        self.fetch.return_value = page()
        self.assertEqual(self.fetch_window(), [])

    def test_page_budget(self):
        self.fetch.return_value = page(sample(), total=pipeline.MAX_PAGES + 1)
        with self.assertRaises(RuntimeError):
            self.fetch_window()
        self.fetch.assert_called_once()

    def test_repeated_page(self):
        self.fetch.return_value = page(sample(), total=2)
        with self.assertRaises(RuntimeError):
            self.fetch_window()

    def test_transport_retry_is_bounded(self):
        self.fetch.side_effect = httpx.ReadTimeout("timeout")
        with self.assertRaises(httpx.ReadTimeout):
            self.fetch_window()
        self.assertEqual(self.fetch.call_count, 2)

    def test_rate_limit_stops_immediately(self):
        request = httpx.Request("GET", "https://example.com")
        response = httpx.Response(429, request=request)
        self.fetch.side_effect = httpx.HTTPStatusError("429", request=request, response=response)
        with self.assertRaises(httpx.HTTPStatusError):
            self.fetch_window()
        self.fetch.assert_called_once()


class LocalIngestionTests(unittest.TestCase):
    def setUp(self):
        self.conn = self.enterContext(connect("writer", local=True))
        self.enterContext(self.conn.transaction(force_rollback=True))
        pipeline.check_local_writer(self.conn)
        raw = sample()
        self.article = clean_article(pipeline.parse_articles(page(raw))[0])

    def test_replay_and_multiple_tickers(self):
        for symbol, new, links in [
            ("NVDA", 1, 1), ("NVDA", 0, 0), ("MSFT", 0, 1),
            ("MSFT", 0, 0), ("AAPL", 0, 1), ("AAPL", 0, 0),
        ]:
            stats = save_articles(self.conn, symbol, "NASDAQ", [self.article])
            self.assertEqual(stats, dict(inserted=new, existing=1 - new, links_created=links))
        counts = self.conn.execute(
            "SELECT count(DISTINCT a.id), count(t.ticker_id) FROM public.articles a "
            "JOIN public.article_tickers t ON t.article_id = a.id WHERE a.url = %s",
            (self.article["url"],),
        ).fetchone()
        self.assertEqual(counts, (1, 3))

    def test_unknown_listing(self):
        with self.assertRaises(ValueError):
            save_articles(self.conn, "NVDA", "UNKNOWN", [self.article])

    def test_failed_batch_undoes_first_insert(self):
        with self.assertRaises(KeyError):
            save_articles(self.conn, "NVDA", "NASDAQ", [self.article, {}])
        self.assertIsNone(self.conn.execute(
            "SELECT id FROM public.articles WHERE url = %s", (self.article["url"],)
        ).fetchone())

    def test_failed_link_rolls_back_article_and_checkpoint(self):
        self.enterContext(patch.object(pipeline, "connect", return_value=nullcontext(self.conn)))
        query = f"NVIDIA {uuid4().hex}"
        self.enterContext(patch.object(pipeline, "get_search_query", return_value=query))
        item = sample(query)
        self.enterContext(patch.object(pipeline, "fetch_news", return_value=page(item)))
        with patch("phoenix.ingestion.persistence.link_article_ticker", side_effect=RuntimeError):
            with self.assertRaises(RuntimeError):
                pipeline.ingest_news("NVDA", "NASDAQ", "test")
        self.assertIsNone(self.conn.execute(
            "SELECT id FROM public.articles WHERE url = %s", (item["url"],)
        ).fetchone())
        self.assertIsNone(self.conn.execute(
            "SELECT ticker_id FROM public.gnews_checkpoints WHERE query = %s", (query,)
        ).fetchone())

    def test_pipeline_checkpoint_and_replay(self):
        self.enterContext(patch.object(pipeline, "connect", return_value=nullcontext(self.conn)))
        self.enterContext(patch.object(pipeline, "get_search_query", return_value="NVIDIA Test"))
        fetch = self.enterContext(patch.object(pipeline, "fetch_news"))
        clock = self.enterContext(patch.object(pipeline, "datetime"))
        now = datetime(2026, 12, 18, 3, 34, tzinfo=timezone.utc)
        clock.now.return_value = now
        item = sample("NVIDIA Test earnings")
        fetch.return_value = page(item, sample("Unrelated hearing"))
        stats = pipeline.ingest_news("NVDA", "NASDAQ", "test")
        self.assertEqual(stats, dict(retrieved=2, skipped=1, inserted=1, existing=0, links_created=1))
        end = now - pipeline.DELAY
        self.assertEqual(fetch.call_args.kwargs["end"], end)
        self.assertEqual(fetch.call_args.kwargs["start"], end - pipeline.WINDOW)

        clock.now.return_value = now + timedelta(minutes=1)
        fetch.return_value = page(total=1)
        with self.assertRaises(RuntimeError):
            pipeline.ingest_news("NVDA", "NASDAQ", "test")
        fetch.return_value = page(dict(item, url=item["url"] + "?utm_source=test"))
        replay = pipeline.ingest_news("NVDA", "NASDAQ", "test")
        self.assertEqual(fetch.call_args.kwargs["start"], end - pipeline.OVERLAP)
        self.assertEqual(replay["existing"], 1)
        self.assertEqual(replay["links_created"], 0)
        self.assertEqual(pipeline.ingest_news("NVDA", "NASDAQ", "test")["retrieved"], 0)
        self.assertEqual(fetch.call_count, 3)


if __name__ == "__main__":
    unittest.main()
