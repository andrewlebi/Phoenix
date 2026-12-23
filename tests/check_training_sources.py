import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training import finheadlines, labels, us_news
from training.sources import read_rows


class TrainingSourcesTests(unittest.TestCase):
    def test_blind_review_preserves_decisions(self):
        rows = [{"id": "one", "headline": "Café, Inc.", "sampling_cue": "trade", "synthetic": True}]
        with TemporaryDirectory() as folder:
            path = Path(folder) / "review.csv"
            self.assertEqual(labels.review(rows, path), {"pending": 1})
            contents = path.read_text(encoding="utf-8-sig")
            self.assertNotIn("trade", contents)
            path.write_text(contents.rstrip() + "capital_actions\n", encoding="utf-8-sig")
            self.assertEqual(labels.review(rows, path), {"capital_actions": 1})
            with self.assertRaisesRegex(ValueError, "changed"):
                labels.review([rows[0] | {"headline": "Changed"}], path)

    def test_review_keeps_real_data_out(self):
        with TemporaryDirectory() as folder, self.assertRaises(ValueError):
            labels.review([{"id": "a", "headline": "Real", "synthetic": False}], Path(folder) / "test.csv")

    def test_expansion_preserves_pilot_and_rejects_real_overlap(self):
        records = [{"id": "1", "headline": "Apple launches a product"}]
        with TemporaryDirectory() as folder, patch.object(finheadlines, "DATA", Path(folder)):
            out = Path(folder) / "processed"
            pilot = out / "synthetic_us_candidates.jsonl"
            finheadlines.save_jsonl(pilot, records)
            with patch.object(finheadlines, "corpus", return_value=records):
                finheadlines.prepare(1)
                self.assertEqual(read_rows(pilot), records)
                self.assertTrue((out / "synthetic_us_candidates_1.jsonl").exists())
                with self.assertRaisesRegex(ValueError, "available"):
                    finheadlines.prepare(2)
                finheadlines.save_jsonl(out / "us_business_review.jsonl", [
                    {"headline": "APPLE   launches a product"}
                ])
                with self.assertRaisesRegex(ValueError, "overlaps"):
                    finheadlines.prepare(1)

    def test_us_filter_and_template_duplicates(self):
        rows = finheadlines.sample([
            {"id": "1", "headline": "Apple raises dividend by 4%"},
            {"id": "2", "headline": "APPLE  raises dividend by 6%"},
            {"id": "3", "headline": "UK retailer reports earnings"},
            {"id": "4", "headline": "Federal Reserve leaves rates unchanged"},
        ])
        self.assertEqual({r["id"] for r in rows}, {"finmix-1", "finmix-4"})
        self.assertTrue(all(r["synthetic"] and not r["label"] and not r["split"] for r in rows))

    def test_sampling_is_repeatable_and_bounded(self):
        records = [{"id": name, "headline": f"Tesla {name} announced"}
                   for name in ("merger", "dividend", "price target", "earnings")]
        rows = finheadlines.sample(records, 3)
        self.assertEqual(rows, finheadlines.sample(records, 3))
        self.assertEqual(len(rows), 3)
        self.assertEqual(len({row["sampling_cue"] for row in rows}), 3)

    def test_bad_snapshot_rejected_before_loading(self):
        with TemporaryDirectory() as folder, patch.object(finheadlines, "DATA", Path(folder)):
            path = Path(folder) / "raw" / "finheadlinemix.parquet"
            path.parent.mkdir()
            path.write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError, "checksum"):
                list(finheadlines.corpus())

    @patch("training.us_news.wiki_dates")
    @patch("training.us_news.fetch_headlines")
    def test_real_rows_need_both_categories_and_review(self, fetch, dates):
        page = {"pageid": 3, "ns": 0, "title": "Company announces merger",
                "timestamp": "2026-01-01T12:00:00Z"}
        fetch.side_effect = [[page], [page, page | {"pageid": 4}]]
        dates.return_value = [{"pageid": 3, "categories": ["Published", "May 1, 2023"]}]
        with TemporaryDirectory() as folder, patch.object(us_news, "DATA", Path(folder)):
            us_news.main()
            us_news.main()
            self.assertEqual(fetch.call_count, 2)
            dates.assert_called_once()
            row, = read_rows(Path(folder) / "processed" / "us_business_review.jsonl")
            self.assertFalse(row["synthetic"])
            self.assertIsNone(row["published_at"])
            self.assertEqual(row["publication_date_candidate"], "2023-05-01")
            self.assertEqual(row["rights_status"], "pending")
