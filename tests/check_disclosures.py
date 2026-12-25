import unittest
from datetime import datetime, timezone
from unittest.mock import patch

from phoenix.ingestion.disclosures import CIKS, PUBLISHER, disclosures
from phoenix.ingestion.feeds import WIRE, WIRE_BRIEF, wire_records
from phoenix.ingestion.senate import SENATE, senate_briefs
from phoenix.ui.chat import disclosure_ids


def fixture():
    return {"cik": 1045810, "filings": {"recent": {
        "form": ["8-K", "10-Q"],
        "accessionNumber": ["0001045810-25-000001", "0001045810-25-000002"],
        "acceptanceDateTime": ["2025-06-30T20:00:00Z", "2025-05-31T21:00:00Z"],
        "reportDate": ["2025-06-29", "2025-04-30"],
        "items": ["5.07,9.01", ""],
        "primaryDocument": ["vote.htm", "report.htm"],
    }}}


class DisclosureTests(unittest.TestCase):
    def test_source_and_dates(self):
        first, second = disclosures("NVDA", fixture())
        self.assertIn("shareholder vote", first["headline"])
        self.assertIn("2025-04-30", second["headline"])
        self.assertEqual(second["published_at"], datetime(2025, 5, 31, 21, tzinfo=timezone.utc))
        self.assertEqual(first["url"], "https://www.sec.gov/Archives/edgar/data/1045810/000104581025000001/vote.htm")

    def test_reject_wrong_entity_and_unsafe_path(self):
        data = fixture()
        with self.assertRaises(ValueError):
            disclosures("MSFT", data)
        data["filings"]["recent"]["primaryDocument"][0] = "../outside.htm"
        self.assertEqual(len(disclosures("NVDA", data)), 1)

    def test_reject_misaligned_data(self):
        data = fixture()
        data["filings"]["recent"]["items"].pop()
        with self.assertRaises(ValueError):
            disclosures("NVDA", data)

    def test_fund_report(self):
        data = fixture()
        data["cik"] = CIKS["SPY"]
        rows = data["filings"]["recent"]
        rows["form"] = ["NPORT-P", "4"]
        rows["primaryDocument"][0] = "xslFormNPORT-P_X01/primary_doc.xml"
        result = disclosures("SPY", data)
        self.assertEqual(len(result), 1)
        self.assertIn("portfolio holdings", result[0]["headline"])

    @patch("phoenix.ui.chat.reader")
    def test_restrict_automatic_approval_to_issuer_documents(self, reader):
        url = disclosures("NVDA", fixture())[0]["url"]
        conn = reader.return_value.__enter__.return_value
        conn.execute.return_value.fetchall.return_value = [
            (1, url, PUBLISHER), (2, url.replace("1045810/", "320193/"), PUBLISHER),
            (3, url.replace("www.sec.gov", "other.org"), PUBLISHER), (4, url + "?redirect", PUBLISHER),
        ]
        self.assertEqual(disclosure_ids("NVDA", "NASDAQ", "test"), {1})

    @patch("phoenix.ui.chat.reader")
    def test_publisher_and_source_must_match(self, reader):
        url = "https://capitaldatawire.com/stories/example"
        senate = senate_briefs()[0][1]["url"]
        conn = reader.return_value.__enter__.return_value
        conn.execute.return_value.fetchall.return_value = [
            (1, url, WIRE), (2, url, WIRE_BRIEF), (3, url, PUBLISHER),
            (4, senate, SENATE), (5, senate, WIRE), (6, url + "?redirect", WIRE),
            (7, senate + "other", SENATE),
        ]
        self.assertEqual(disclosure_ids("NVDA", "NASDAQ", "mixed"), {1, 2, 4})
        self.assertEqual(disclosure_ids("MSFT", "NASDAQ", "mixed"), {1, 2})
        self.assertEqual(disclosure_ids("SPY", "NYSE Arca", "mixed"), set())

    def test_wire_deduplication_relevance_and_utc(self):
        item = b"""<item><title>NVIDIA announces new chips</title>
        <link>https://capitaldatawire.com/stories/new-chips/</link>
        <pubDate>Mon, 21 Dec 2026 12:15:00 -0500</pubDate></item>"""
        feed = b"<rss><channel>" + item * 2 + b"</channel></rss>"
        rows = wire_records("NVDA", feed)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["published_at"], datetime(2026, 12, 21, 17, 15, tzinfo=timezone.utc))
        self.assertEqual(wire_records("AAPL", feed), [])
        self.assertEqual(wire_records("NVDA", feed.replace(b"capitaldatawire.com", b"example.org")), [])
        self.assertEqual(wire_records("NVDA", feed.replace(b" -0500", b"")), [])
