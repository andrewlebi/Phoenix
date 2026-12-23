import json
from collections import Counter
from pathlib import Path

import httpx


WIKINEWS_URL = "https://en.wikinews.org/w/api.php"
CATEGORY = "Category:Economy and business"
DATA = Path(__file__).resolve().parents[1] / "data"


def fetch_headlines(
    limit: int = 20, max_pages: int = 2, *, category: str = CATEGORY, recent: bool = False
) -> list[dict]:
    if not 1 <= limit <= 500 or max_pages < 1:
        raise ValueError("Use 1–500 records per page and at least one page.")
    params = {
        "action": "query",
        "list": "categorymembers",
        "cmtitle": category,
        "cmnamespace": 0,
        "cmlimit": limit,
        "format": "json",
    }
    if recent:
        params.update(cmsort="timestamp", cmdir="desc", cmprop="ids|title|timestamp")
    headers = {"User-Agent": "PhoenixDatasetBot/0.1 (https://github.com/andrewlebi)"}
    records = []
    for _ in range(max_pages):
        response = httpx.get(WIKINEWS_URL, params=params, headers=headers, timeout=20)
        response.raise_for_status()
        data = response.json()
        if "error" in data:
            raise RuntimeError(f"Wikinews API error: {data['error']}")
        members = data.get("query", {}).get("categorymembers")
        if not isinstance(members, list):
            raise ValueError("Missing or invalid Wikinews category members.")
        records.extend(members)
        if "continue" not in data:
            break
        params.update(data["continue"])
    return records


def normalize_headline(title: str) -> str:
    return " ".join(title.split()).casefold()


def process_headlines(records: list[dict]) -> list[dict]:
    seen_ids = set()
    headlines = []
    for record in records:
        page_id = record.get("pageid")
        title = record.get("title")
        if type(page_id) is not int or page_id <= 0 or record.get("ns") != 0:
            raise ValueError("Expected a Wikinews article with a positive page ID.")
        if not isinstance(title, str) or not title.strip():
            raise ValueError(f"Missing title for page {page_id}.")
        if page_id in seen_ids:
            continue
        seen_ids.add(page_id)
        headlines.append({
            "id": f"enwikinews-{page_id}",
            "headline": title,
            "normalized_headline": normalize_headline(title),
            "source": "English Wikinews",
            "source_url": f"https://en.wikinews.org/?curid={page_id}",
            "published_at": None,
            "license": None,
        })
    counts = Counter(row["normalized_headline"] for row in headlines)
    for row in headlines:
        row["matching_title"] = counts[row["normalized_headline"]] > 1
    return headlines


def save_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    raw = DATA / "raw" / "wikinews.jsonl"
    processed = DATA / "processed" / "headlines.jsonl"
    if raw.exists():
        print(f"Using saved sample from {raw}")
        records = [json.loads(line) for line in raw.read_text(encoding="utf-8").splitlines()]
    else:
        records = fetch_headlines()
        if not records:
            raise ValueError("No category members returned. No sample saved.")
        save_jsonl(raw, records)
    headlines = process_headlines(records)
    if processed.exists():
        saved = [json.loads(line) for line in processed.read_text(encoding="utf-8").splitlines()]
        if saved != headlines:
            raise FileExistsError(f"Existing sample differs. Preserving {processed}")
    else:
        save_jsonl(processed, headlines)
    print(f"Raw records: {len(records)} | Unique pages: {len(headlines)}")
    print(f"Pages with matching titles: {sum(row['matching_title'] for row in headlines)}")


if __name__ == "__main__":
    main()
