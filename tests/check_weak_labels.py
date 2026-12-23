import csv
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from training import weak_labels as rules


class WeakLabelsTests(unittest.TestCase):
    def test_categories(self):
        examples = {
            "earnings_guidance": "Apple reports quarterly revenue",
            "analyst_ratings": "Analyst raises price target for Apple",
            "product_launch": "Apple unveils new tablet",
            "deals_partnerships": "Tesla partners with utility",
            "legal_regulatory": "SEC launches investigation",
            "leadership_insiders": "Microsoft CEO steps down",
            "capital_actions": "Apple raises quarterly dividend",
            "conflict_geopolitics": "Geopolitical tensions drive oil prices higher",
            "trade_tariffs": "New chip export controls",
            "rates_economy": "Fed cuts interest rates",
            "politics_government": "Senate passes infrastructure bill",
            "technology_breakthrough": "Researchers demonstrate quantum advantage",
            "general_news": "Manufacturer announces 500 job cuts",
        }
        self.assertEqual(set(examples), set(rules.LABELS))
        for name, title in examples.items():
            with self.subTest(title=title):
                self.assertEqual(rules.classify(title)["weak_label"], name)

    def test_abstention(self):
        for title, reason in [
            ("Apple reports earnings and announces share buyback", "conflict"),
            ("Defense contractor wins contract amid geopolitical tensions", "no_match"),
            ("Tesla denies share buyback rumors", "uncertain"),
            ("Apple to acquire rival?", "uncertain"),
        ]:
            result = rules.classify(title)
            self.assertEqual(result["reason"], reason)
            self.assertIsNone(result["weak_label"])

    def test_guard_and_independence(self):
        row = dict(id="a", headline="APPLE announces share‑repurchase", sampling_cue="trade",
                   synthetic=True, split=None, label=None)
        self.assertEqual(rules.evaluate([row])[0]["weak_label"], "capital_actions")
        for override in ({"synthetic": False}, {"split": "test"}, {"label": "other"}, {}):
            with self.assertRaises(ValueError):
                rules.evaluate([row, row | override])

    def test_review_files_and_replay(self):
        rows = [dict(id=str(i), headline=h, synthetic=True, split=None, label=None)
                for i, h in enumerate(["Fed cuts rates", "Mixed news"])]
        with TemporaryDirectory() as tmp, patch.object(rules, "DATA", Path(tmp)):
            folder = Path(tmp) / "processed"
            rules.save_jsonl(folder / "synthetic_us_candidates_10000.jsonl", rows)
            rules.main()
            audit = Path(tmp) / "review/audit_v1.csv"
            with audit.open(encoding="utf-8-sig") as file:
                item, = csv.DictReader(file)
                self.assertEqual(item, {"id": "0", "headline": "Fed cuts rates", "decision": ""})
            edited = audit.read_bytes().rstrip() + b"rates_economy\n"
            audit.write_bytes(edited)
            rules.main()
            self.assertEqual(audit.read_bytes(), edited)
            self.assertIn("1/1 (100.0%)", rules.audit_score(audit, rules.evaluate(rows[:1])))
            self.assertEqual(rules.read_rows(folder / "rules_v1/abstentions.jsonl")[0]["id"], "1")
