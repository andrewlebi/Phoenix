import unittest
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from training.compare import compare, frozen_rows


class ComparisonTests(unittest.TestCase):
    def test_paired_subset(self):
        report = compare([0, 0, 1], [0, 1, 1], [0, None, 0])
        self.assertAlmostEqual(report["coverage"], 2 / 3)
        self.assertEqual(report["model_covered"]["accuracy"], 1)
        self.assertEqual(report["rules_covered"]["accuracy"], 0.5)
        self.assertEqual(report["rules_covered"]["kappa"], 0)
        self.assertAlmostEqual(report["model_all"]["macro_f1_supported"], 2 / 3)
        self.assertEqual(report["model_all"]["confusion_matrix"][0][1], 1)

    def test_abstentions(self):
        report = compare([0], [0], [None])
        self.assertEqual(report["coverage"], 0)
        self.assertEqual(report["rules_covered"], {})
        self.assertIsNone(report["model_all"]["kappa"])

    def test_freeze(self):
        with TemporaryDirectory() as temp:
            folder = Path(temp)
            data = folder / "frozen.csv"
            header = "id,status,headline,decision,prior_log,license_url\n"
            first = "a,include,Example,0,,source\n"
            second = "b,source_pending,Example2,1,,\n"
            def freeze(rows):
                data.write_text(header + rows, encoding="utf-8")
                (folder / "frozen.sha256").write_text(sha256(data.read_bytes()).hexdigest())
            freeze(first + second)
            self.assertEqual([r["id"] for r in frozen_rows(folder)[1]], ["a"])
            data.write_text(header + first)
            with self.assertRaises(ValueError):
                frozen_rows(folder)
            for invalid in (first + first, second, first.replace(",0,,", ",0,1,")):
                freeze(invalid)
                with self.assertRaises(ValueError):
                    frozen_rows(folder)
