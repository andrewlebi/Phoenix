import unittest

from training.augment import EXAMPLES, augment
from training.confidence import selective
from training.labels import LABELS
from training.train import class_weights


class ImprovementTests(unittest.TestCase):
    def test_threshold(self):
        result = selective([1, 1, 2], [1, 2, 1], [0.8, 0.9, 0.4], 0.8)
        self.assertEqual(result["answered"], 2)
        self.assertEqual(result["accuracy"], 0.5)
        self.assertIsNone(selective([1], [1], [0.2], 0.8)["accuracy"])
        with self.assertRaises(ValueError):
            selective([1], [1], [float("nan")], 0.9)

    def test_training_only(self):
        ambiguous = {"headline": "Payout rises with earnings", "weak_label": LABELS[0]}
        clean = {"headline": "Payout rises", "weak_label": LABELS[6]}
        splits = {"train": [ambiguous, clean], "validation": [ambiguous]}
        rows = augment(splits)
        self.assertNotIn(ambiguous, rows)
        self.assertIn(clean, rows)
        self.assertEqual(len(rows), 1 + sum(map(len, EXAMPLES.values())))
        self.assertEqual(splits["validation"], [ambiguous])
        splits["validation"] = [rows[-1]]
        with self.assertRaises(ValueError):
            augment(splits)

    def test_weights(self):
        rows = [{"label_id": i} for i in range(len(LABELS))]
        self.assertEqual(set(class_weights(rows).values()), {1})
        rows.append({"label_id": 0})
        weights = class_weights(rows)
        self.assertEqual(weights[LABELS[1]], 2 * weights[LABELS[0]])
        with self.assertRaises(ValueError):
            class_weights(rows[:2])
