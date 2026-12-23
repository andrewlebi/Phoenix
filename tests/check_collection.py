import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import httpx

from training import collect
from training import sources


class SourceTests(unittest.TestCase):
    def test_date_policy(self):
        for day, license_name in [
            ("July 19, 2005", "Public domain"),
            ("September 25, 2005", None),
            ("February 1, 2010", "CC BY 2.5"),
            ("December 16, 2024", None),
            ("December 17, 2024", "CC BY 4.0"),
        ]:
            with self.subTest(day=day):
                self.assertEqual(sources.wiki_metadata(["Published", day])[1], license_name)

    def test_missing_or_ambiguous_dates(self):
        for categories in (["Published"], ["March 4, 2020"],
                           ["Published", "May 1, 2022", "May 2, 2022"]):
            self.assertEqual(sources.wiki_metadata(categories), (None, None))

    def test_category_continuation(self):
        def handler(request):
            body = {}
            name = "Published"
            if "clcontinue" not in request.url.params:
                body["continue"] = {"clcontinue": "next", "continue": "||"}
                name = "January 1, 2010"
            body["query"] = {"pages": [{"pageid": 1, "categories": [{"title": "Category:" + name}]}]}
            return httpx.Response(200, json=body)

        with httpx.Client(transport=httpx.MockTransport(handler)) as client:
            rows = sources.wiki_dates(client, [{"pageid": 1}])
        self.assertEqual(rows[0]["categories"], ["January 1, 2010", "Published"])

    def test_candidate_is_not_approved(self):
        rows = collect.process_headlines([{"pageid": 3, "title": "Title", "ns": 0}])
        sources.enrich(rows, [{"pageid": 3, "categories": ["Published", "July 1, 2020"]}])
        self.assertEqual(rows[0]["publication_date_candidate"], "2020-07-01")
        self.assertIsNone(rows[0]["published_at"])
        self.assertIsNone(rows[0]["license"])
        self.assertEqual(rows[0]["rights_status"], "pending")

    @patch("training.collect.httpx.get")
    def test_company_category(self, get):
        get.return_value = response([])
        collect.fetch_headlines(category="Category:Microsoft")
        self.assertEqual(get.call_args.kwargs["params"]["cmtitle"], "Category:Microsoft")


def response(rows: list[dict], **extra) -> httpx.Response:
    return httpx.Response(
        200, request=httpx.Request("GET", collect.WIKINEWS_URL),
        json={"query": {"categorymembers": rows}, **extra},
    )


class CollectionTests(unittest.TestCase):
    def setUp(self):
        self.article = {"pageid": 1, "ns": 0, "title": "Café raises $2.5B"}

    @patch("training.collect.httpx.get")
    def test_empty_page_with_continuation(self, get):
        token = {"continue": "-||", "cmcontinue": "abc"}
        get.side_effect = [response([], **{"continue": token}), response([self.article])]
        self.assertEqual(collect.fetch_headlines(max_pages=3), [self.article])
        for key, value in token.items():
            self.assertEqual(get.call_args.kwargs["params"][key], value)
        self.assertEqual(get.call_count, 2)

    @patch("training.collect.httpx.get")
    def test_page_cap(self, get):
        get.return_value = response([self.article], **{"continue": {"cmcontinue": "x"}})
        self.assertEqual(len(collect.fetch_headlines()), 2)
        self.assertEqual(get.call_count, 2)

    @patch("training.collect.httpx.get")
    def test_api_error(self, get):
        get.return_value = response([], error={"code": "badrequest"})
        with self.assertRaises(RuntimeError):
            collect.fetch_headlines()

    def test_matching_titles_keep_distinct_pages(self):
        other = dict(self.article, pageid=2, title="CAFÉ   raises $2.5b")
        rows = collect.process_headlines([self.article, self.article, other])
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(row["matching_title"] for row in rows))
        self.assertEqual(rows[1]["headline"], other["title"])
        self.assertEqual(rows[0]["normalized_headline"], "café raises $2.5b")

    def test_invalid_article(self):
        for field in ({"title": "  "}, {"pageid": None}, {"ns": 14}):
            with self.assertRaises(ValueError):
                collect.process_headlines([self.article | field])

    @patch("training.collect.fetch_headlines")
    def test_repeat_run_uses_saved_sample(self, fetch):
        fetch.return_value = [self.article, self.article]
        with TemporaryDirectory() as folder, patch.object(collect, "DATA", Path(folder)):
            collect.main()
            collect.main()
            fetch.assert_called_once()
            path = Path(folder) / "processed" / "headlines.jsonl"
            self.assertEqual(json.loads(path.read_text(encoding="utf-8"))["headline"], self.article["title"])
            with self.assertRaises(FileExistsError):
                collect.save_jsonl(path, [])
