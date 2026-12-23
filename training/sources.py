import json
from collections import Counter
from datetime import date, datetime
from pathlib import Path

import httpx

from training.collect import DATA, WIKINEWS_URL, fetch_headlines, process_headlines, save_jsonl


ISSUERS = {"MSFT": "Microsoft", "AAPL": "Apple Inc."}


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def wiki_dates(client: httpx.Client, sample: list[dict]) -> list[dict]:
    categories = {row["pageid"]: set() for row in sample}
    params = {
        "action": "query", "format": "json", "formatversion": 2,
        "prop": "categories", "cllimit": 500,
        "pageids": "|".join(map(str, categories)),
    }
    while True:
        response = client.get(WIKINEWS_URL, params=params)
        response.raise_for_status()
        body = response.json()
        if "error" in body:
            raise ValueError(body["error"])
        for page in body["query"]["pages"]:
            categories[page["pageid"]].update(
                item["title"].removeprefix("Category:") for item in page.get("categories", [])
            )
        if "continue" not in body:
            break
        params.update(body["continue"])
    return [{"pageid": key, "categories": sorted(values)} for key, values in categories.items()]


def wiki_metadata(categories: list[str]) -> tuple[str | None, str | None]:
    dates = set()
    for category in categories:
        try:
            dates.add(datetime.strptime(category, "%B %d, %Y").date())
        except ValueError:
            continue
    if len(dates) != 1 or "Published" not in categories:
        return None, None
    day = dates.pop()
    license_name = None
    if day < date(2005, 9, 25):
        license_name = "Public domain"
    elif date(2005, 9, 25) < day < date(2024, 12, 16):
        license_name = "CC BY 2.5"
    elif day > date(2024, 12, 16):
        license_name = "CC BY 4.0"
    return day.isoformat(), license_name


def enrich(rows: list[dict], metadata: list[dict]) -> None:
    dates = {f"enwikinews-{r['pageid']}": wiki_metadata(r["categories"]) for r in metadata}
    for row in rows:
        row["publication_date_candidate"], row["license_candidate"] = dates[row["id"]]
        row["rights_status"] = "pending"
        row["rights_policy"] = "https://en.wikinews.org/wiki/Wikinews:Copyright"
        row["attribution"] = "Wikinews"


def main() -> None:
    raw = DATA / "raw"
    target = DATA / "processed" / "us_issuer_candidates.jsonl"
    records = []
    tickers = {}
    for symbol, company in ISSUERS.items():
        path = raw / f"wikinews_{symbol}.jsonl"
        if not path.exists():
            members = fetch_headlines(limit=20, max_pages=1, category=f"Category:{company}")
            if not members:
                raise ValueError(f"No pages found for {company}")
            save_jsonl(path, members)
        for item in read_rows(path):
            records.append(item)
            tickers.setdefault(item["pageid"], set()).add(symbol)
    rows = process_headlines(records)
    for row in rows:
        row["category_tickers"] = sorted(tickers[int(row["id"].removeprefix("enwikinews-"))])
    metadata = raw / "us_issuer_categories.jsonl"
    if not metadata.exists():
        with httpx.Client(timeout=20, headers={
            "User-Agent": "PhoenixDatasetBot/0.1 (https://github.com/andrewlebi)"
        }) as client:
            save_jsonl(metadata, wiki_dates(client, [{"pageid": key} for key in tickers]))
    enrich(rows, read_rows(metadata))
    if not target.exists():
        save_jsonl(target, rows)
    elif read_rows(target) != rows:
        raise FileExistsError(f"Preserving changed file {target}")
    print(Counter(row["source"] for row in rows))
    print(Counter(row["license_candidate"] for row in rows))


if __name__ == "__main__":
    main()
