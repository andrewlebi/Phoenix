import unittest

from training.quality import expand, key, revised, screen


class QualityTests(unittest.TestCase):
    def test_treasury_is_not_company(self):
        self.assertEqual(revised("U.S. Treasury announces bond buyback program")["weak_label"], "rates_economy")
        self.assertEqual(revised("Apple announces share buyback program")["weak_label"], "capital_actions")

    def test_multiple_events(self):
        self.assertIsNone(revised("Apple reports quarterly earnings and plans a dividend")["weak_label"])

    def test_review_context_preserves_original(self):
        title = "Union calls for CEO resignation"
        row = dict(headline=title, **revised(title))
        self.assertIsNone(screen(row)["weak_label"])
        self.assertEqual(row["weak_label"], "leadership_insiders")

    def test_rare_expansion(self):
        records = [dict(id=str(i), headline=t) for i, t in enumerate([
            "Apple announces 50 job cuts", "Apple announces 30 job cuts",
            "Microsoft CFO resigns", "Local firm announces layoffs",
            "Tesla announces layoffs", "Apple launches tablet"
        ])]
        extra = expand([records[0]], records, {key(records[4]["headline"])})
        self.assertEqual([r["headline"] for r in extra], ["Microsoft CFO resigns"])
        self.assertTrue(extra[0]["synthetic"])
