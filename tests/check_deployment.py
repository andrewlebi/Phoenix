import os
import unittest
from pathlib import Path
from unittest.mock import patch

from phoenix.database.connection import connect
from phoenix.tools._common import reader
from phoenix.tools.company import search_company_news


class DeploymentTests(unittest.TestCase):
    @patch.dict(os.environ, {"PHOENIX_DATABASE": "supabase"})
    @patch("phoenix.tools._common.connect")
    def test_hosted_reader(self, connection):
        with reader() as conn:
            connection.assert_called_once_with("reader", local=False)
            self.assertEqual([call.args[0] for call in conn.execute.call_args_list], [
                "SET TRANSACTION READ ONLY", "SET LOCAL search_path = pg_catalog, extensions, public",
            ])

    @patch.dict(os.environ, {"PHOENIX_DATABASE": "invalid"})
    @patch("phoenix.tools._common.connect")
    def test_invalid_target(self, connection):
        with self.assertRaises(ValueError), reader():
            self.fail("Invalid database target was accepted")
        connection.assert_not_called()

    @patch("phoenix.tools.company.hybrid_search")
    @patch("phoenix.tools.company.reader")
    def test_empty_listing_skips_model(self, connection, search):
        conn = connection.return_value.__enter__.return_value
        conn.execute.return_value.fetchone.return_value = (False,)
        self.assertEqual(search_company_news("earnings", "NVDA", "NASDAQ")["status"], "no_results")
        search.assert_not_called()

    @patch.dict(os.environ, {
        "SUPABASE_DB_HOST": "db.example.org", "SUPABASE_READER_USER": "phoenix_reader.example",
        "SUPABASE_READER_PASSWORD": "dummy", "SUPABASE_SSL_ROOT_CERT": "-----BEGIN CERTIFICATE-----\ntest",
    })
    def test_inline_certificate(self):
        def check(**kwargs):
            self.assertEqual(kwargs["sslmode"], "verify-full")
            path = Path(kwargs["sslrootcert"])
            self.assertEqual(path.read_text().strip(), os.environ["SUPABASE_SSL_ROOT_CERT"])
            return path

        with patch("phoenix.database.connection.psycopg.connect", side_effect=check):
            path = connect("reader")
        self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
