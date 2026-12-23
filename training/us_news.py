from collections import Counter

import httpx

from training.collect import CATEGORY, DATA, fetch_headlines, process_headlines, save_jsonl
from training.sources import enrich, read_rows, wiki_dates


def get_category(name: str, category: str) -> list[dict]:
    path = DATA / "raw" / f"recent_{name}.jsonl"
    if not path.exists():
        rows = fetch_headlines(500, 1, category=category, recent=True)
        if not rows:
            raise ValueError(f"Empty category: {category}")
        save_jsonl(path, rows)
    return read_rows(path)


def main() -> None:
    us_ids = {r["pageid"] for r in get_category("us", "Category:United States")}
    matches = [r for r in get_category("business", CATEGORY) if r["pageid"] in us_ids]
    if not matches:
        raise ValueError("No US business pages in this sample.")
    path = DATA / "raw" / "us_business_categories.jsonl"
    if not path.exists():
        metadata = []
        headers = {"User-Agent": "PhoenixDatasetBot/0.1 (https://github.com/andrewlebi)"}
        with httpx.Client(timeout=20, headers=headers) as client:
            for offset in range(0, len(matches), 50):
                metadata.extend(wiki_dates(client, matches[offset:offset + 50]))
        save_jsonl(path, metadata)
    rows = process_headlines(matches)
    enrich(rows, read_rows(path))
    for row in rows:
        row["synthetic"] = False
        row["review_status"] = "pending"
    target = DATA / "processed" / "us_business_review.jsonl"
    if not target.exists():
        save_jsonl(target, rows)
    elif read_rows(target) != rows:
        raise FileExistsError(f"Preserving changed file {target}")
    print("Review candidates:", len(rows))
    print(Counter((row["publication_date_candidate"] or "unknown")[:4] for row in rows))


if __name__ == "__main__":
    main()
