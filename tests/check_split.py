import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from training import split


class SplitTests(unittest.TestCase):
    def test_connected_pairs_stay_together(self):
        angles = np.deg2rad([0, 22, 44, 180])
        vectors = np.column_stack([np.cos(angles), np.sin(angles)])
        rows = [dict(id=str(i), headline=str(i)) for i in range(4)]
        self.assertEqual(sorted(map(len, split.group_rows(rows, vectors).values())), [1, 3])

    def test_normalized_duplicate_stays_together(self):
        rows = [dict(id="a", headline="Test"), dict(id="b", headline=" TEST ")]
        self.assertEqual(len(split.group_rows(rows, np.eye(2))), 1)

    def test_partition_and_training_weights(self):
        groups = {}
        for label in split.LABELS:
            for i in range(10):
                key = f"{label}-{i}"
                groups[key] = [dict(id=key, headline=key, weak_label=label)]
        reserved = {"general_news-1"}
        train, dev = split.partition(groups, reserved)
        self.assertEqual((train, dev), split.partition(groups, reserved))
        self.assertEqual(len(dev), 13)
        self.assertFalse(reserved & {r["id"] for r in dev})
        self.assertEqual(set(split.weights(train).values()), {1.0})
        train.append(train[0])
        self.assertLess(split.weights(train)[train[0]["weak_label"]], 1)

    def test_semantic_leakage_rejected(self):
        rows = [dict(id=i, headline=i, group_id=i) for i in ("a", "b")]
        with self.assertRaisesRegex(ValueError, "Similar"):
            split.check_overlap(rows, np.ones((2, 1)), rows[:1], rows[1:], set())

    def test_preserve_human_work(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "review.csv"
            rows = [dict(id="a", headline="News", rights_status="pending")]
            split.prepare_review(path, rows)
            with path.open(encoding="utf-8-sig") as source:
                self.assertEqual(next(csv.DictReader(source))["decision"], "")
            edited = path.read_bytes().rstrip() + b"review\n"
            path.write_bytes(edited)
            split.prepare_review(path, rows)
            self.assertEqual(path.read_bytes(), edited)

    def test_export_refuses_overwrite(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.jsonl"
            split.save(path, "original")
            with self.assertRaises(FileExistsError):
                split.save(path, "different")
