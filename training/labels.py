import csv
from collections import Counter
from pathlib import Path


LABELS = (
    "earnings_guidance", "analyst_ratings", "product_launch", "deals_partnerships",
    "legal_regulatory", "leadership_insiders", "capital_actions", "conflict_geopolitics",
    "trade_tariffs", "rates_economy", "politics_government", "technology_breakthrough",
    "general_news",
)


def review(rows: list[dict], path: Path) -> Counter:
    titles = {row["id"]: row["headline"] for row in rows}
    if not rows or len(titles) != len(rows) or not all(r["synthetic"] for r in rows):
        raise ValueError("Expected distinct synthetic training candidates.")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8-sig", newline="") as output:
            writer = csv.writer(output)
            writer.writerow(["id", "headline", "decision"])
            for key, title in titles.items():
                writer.writerow([key, title, ""])
    counts = Counter()
    with path.open(encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if reader.fieldnames != ["id", "headline", "decision"]:
            raise ValueError("Expected id, headline and decision columns.")
        for row in reader:
            if None in row or row["headline"] != titles.pop(row["id"], None):
                raise ValueError(f"Unexpected or changed record at line {reader.line_num}")
            decision = row["decision"]
            if decision not in (*LABELS, "review", "exclude", ""):
                raise ValueError(f"Unknown decision at line {reader.line_num}")
            counts[decision or "pending"] += 1
    if titles:
        raise ValueError("The review file has missing records.")
    return counts


if __name__ == "__main__":
    from training.collect import DATA
    from training.sources import read_rows

    candidates = read_rows(DATA / "processed" / "synthetic_us_candidates_10000.jsonl")
    print(review(candidates, DATA / "review" / "synthetic_10000.csv"))
