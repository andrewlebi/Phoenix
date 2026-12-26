import json
import unittest
from pathlib import Path
from unittest.mock import patch

from phoenix.ingestion.events import backfill, predict_events
from phoenix.models.events import LABELS, MODEL, THRESHOLD, classify
from training.labels import LABELS as TRAINING_LABELS


class EventCategoryTests(unittest.TestCase):
    def setUp(self):
        self.row = dict(
            headline="Acme declares a dividend",
            event_model=MODEL,
            event_label="deals_partnerships",
            event_confidence=THRESHOLD,
        )

    def test_inclusive_threshold(self):
        self.assertEqual(classify(self.row), ("deals_partnerships", "DeBERTa"))
        self.row["event_confidence"] = THRESHOLD - 0.00001
        self.assertEqual(classify(self.row), ("capital_actions", "Rules"))

    def test_fallback_for_missing_stale_or_invalid_predictions(self):
        for change in (
            {"event_model": "old"},
            {"event_label": "unknown"},
            {"event_confidence": float("nan")},
            {"event_confidence": 1.1},
            {"event_confidence": None},
        ):
            self.assertEqual(classify(self.row | change), ("capital_actions", "Rules"))
        self.assertEqual(
            classify({"headline": "Local fair opens"}), ("general_news", "Rules")
        )

    def test_label_alignment(self):
        cases = json.loads(Path(__file__).with_name("event_holdout.json").read_text())
        self.assertEqual(tuple(LABELS), TRAINING_LABELS)
        self.assertEqual(set(cases), set(LABELS))
        self.assertEqual({len(rows) for rows in cases.values()}, {4})

    @patch("phoenix.ingestion.events.subprocess.run")
    def test_invalid_batch_fails_closed(self, run):
        for data in ([], [self.row, self.row], [self.row | {"event_label": "bad"}]):
            run.return_value.stdout = json.dumps(data)
            with self.assertRaises(ValueError):
                predict_events(["title"])
        run.return_value.stdout = json.dumps([self.row])
        self.assertEqual(predict_events(["title"]), [self.row])
        self.assertNotIn("GROQ_API_KEY", run.call_args.kwargs["env"])

    @patch("phoenix.ingestion.events.eligible_ids", return_value={42})
    @patch("phoenix.ingestion.events.connect")
    @patch("phoenix.ingestion.events.predict_events")
    def test_no_new_work_skips_model_and_writer(self, predict, connect, eligible):
        reader = connect.return_value.__enter__.return_value
        reader.execute.return_value.fetchall.return_value = []
        self.assertEqual(backfill(False), 0)
        connect.assert_called_once_with("reader", local=False)
        predict.assert_not_called()
        self.assertEqual(reader.execute.call_args.args[1], ([42], MODEL))
