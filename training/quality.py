import csv
import random
import re
import unicodedata
from collections import Counter, defaultdict

from training.finheadlines import US, corpus, normalize_headline, sample
from training.weak_labels import DATA, audit_score, classify, read_rows, save_jsonl, write_review


RARE = {
    "leadership_insiders": r"resign\w*|steps? down|retir\w*|appoint\w*|insiders?|ceo|cfo|chief executive|board of directors",
    "conflict_geopolitics": r"geopolitical|military|ceasefire|armed conflict|sanctions|missile|airstrikes?|invasion|naval blockade",
    "technology_breakthrough": r"breakthrough|researchers|scientists|record efficiency|first prototype|quantum advantage",
    "general_news": r"layoffs?|job cuts|jobs|bankruptcy|store closures|data breach|recall\w*|production halt|outage|shutdown",
}
SEARCH = re.compile(r"\b(?:" + "|".join(RARE.values()) + r")\b", re.I)
EXTRA = {
    "leadership_insiders": r"(?:ceo|cfo|executive|chairman|director) (?:\w+ ){0,3}(?:resignation|retirement|departure|steps aside)|insider (?:sales?|purchases?|buying|selling)|(?:named|appointed) (?:as )?(?:new )?(?:ceo|cfo|chief executive)",
    "technology_breakthrough": r"(?:announcing|achieving|reveals?|develops?|demonstrates?|reports?|achieves?|showcases?) .{0,30}breakthrough|(?:scientists|researchers) .{0,25}(?:discover|develop|achieve|demonstrate)|breakthrough (?:battery|technology|processor|chip|quantum|solar|fusion)",
    "conflict_geopolitics": r"(?:due to|driven by|following) (?:rising |escalating )?geopolitical tensions|(?:escalating|rising) geopolitical tensions (?:lift|send|weigh|disrupt)",
    "general_news": r"data breach|(?:cut|shed|eliminate|slash) [\d,]+ jobs|(?:files?|filed) for chapter 11|(?:recalls|recalling) [\d,]+|(?:suffers|experiences|reports) .{0,18}outage|(?:halts|suspends) production",
    "analyst_ratings": r"price objective|(?:downgrades?|upgrades?|cuts? rating) .{0,55}(?:underperform|outperform|hold|sell|buy)",
    "legal_regulatory": r"supreme court (?:upholds|overturns|decides)|(?:sec|ftc|fda) (?:extends|expands|delays|opens) review|(?:opens|reopens|launches) investigation into",
    "deals_partnerships": r"(?:finalizes|concludes) .{0,36}(?:merger|acquisition)",
    "rates_economy": r"(?:u\.s\. |us )?trade deficit (?:expands|narrows|widens)|treasury .{0,65}buyback program",
    "capital_actions": r"(?:quarterly|annual) dividend (?:boost|increases?|raised)",
}
MORE = {k: re.compile(r"\b(?:" + v + r")\b") for k, v in EXTRA.items()}


def revised(title: str) -> dict:
    base = classify(title)
    text = re.sub(r"[-‐‑–—]", " ", " ".join(unicodedata.normalize("NFKC", title).casefold().split()))
    hits = set(base["matches"])
    hits.update(k for k, rule in MORE.items() if rule.search(text))
    if re.search(r"\btreasury .{0,65}buyback program\b", text) and "share" not in text:
        hits.discard("capital_actions")
    if base["reason"] == "uncertain" or re.search(
        r"\b(?:broad market surges|insider trading|breakthrough (?:therapy|device) designation)\b"
        r"|\b(?:sec|fda) .{0,40}(?:approv|clearance|designation).{0,60}\b(?:chip|semiconductor|mosfet|photonic|solar)\w*"
        r"|\b(?:earnings|eps|profit|income)\b.*\b(?:dividend|buyback)\b", text
    ):
        reason = "uncertain"
    else:
        reason = "single_match" if len(hits) == 1 else "conflict" if hits else "no_match"
    return {"reason": reason, "matches": sorted(hits),
            "weak_label": next(iter(hits)) if reason == "single_match" else None}


def key(title: str) -> str:
    return re.sub(r"\d+(?:[,.]\d+)*", "#", normalize_headline(title))


def expand(rows: list[dict], records, blocked: set[str], cap: int = 200) -> list[dict]:
    seen = blocked | {key(row["headline"]) for row in rows}
    groups = defaultdict(list)
    for item in records:
        title = item["headline"]
        if not SEARCH.search(title) or not US.search(title) or key(title) in seen:
            continue
        label = revised(title)["weak_label"]
        if label in RARE:
            groups[label].append(item)
            seen.add(key(title))
    extra = []
    rng = random.Random(42)
    for group in groups.values():
        extra.extend(rng.sample(group, min(cap, len(group))))
    return sample(extra, len(extra)) if extra else []


def screen(row: dict) -> dict:
    title = row["headline"].casefold()
    label = row["weak_label"]
    if (
        (label == "leadership_insiders" and re.search(r"calls? for|demands?|urges?|pressure", title))
        or (label == "technology_breakthrough" and re.search(r"forecast|predict|anticipat|potential", title))
        or (label == "conflict_geopolitics" and re.search(r"sanctions on .{0,25}exports", title))
    ):
        return {**row, "weak_label": None, "reason": "review_context"}
    return row


def main() -> None:
    folder = DATA / "processed"
    rows = read_rows(folder / "synthetic_us_candidates_10000.jsonl")
    if any(r["synthetic"] is not True or r["split"] or r["label"] for r in rows):
        raise ValueError("Expected unassigned synthetic candidates")
    blocked = {key(r["headline"]) for name in ("us_business_review", "us_issuer_candidates")
               for r in read_rows(folder / f"{name}.jsonl")}
    extra = expand(rows, corpus(), blocked)
    combined = rows + extra
    if len({r["id"] for r in combined}) != len(combined) or any(key(r["headline"]) in blocked for r in combined):
        raise ValueError("Unexpected duplicate ID or overlap with real review pool")
    results = [{"id": r["id"], "headline": r["headline"], "label_source": "rules_v2",
                **revised(r["headline"])} for r in combined]
    initial = results[:len(rows)]
    labeled = [r for r in results if r["weak_label"]]
    pending = [r for r in results if not r["weak_label"]]
    checked = [screen(row) for row in results]
    eligible = [r for r in checked if r["weak_label"]]
    held = [r for r in checked if not r["weak_label"]]
    for name, items in (("additional_candidates", extra), ("weak_labels", labeled),
                        ("abstentions", pending), ("screened", eligible), ("review_queue", held)):
        dest = folder / "rules_v2" / f"{name}.jsonl"
        if not dest.exists():
            save_jsonl(dest, items)
        elif read_rows(dest) != items:
            raise FileExistsError(dest)
    review = DATA / "review"
    review.mkdir(exist_ok=True)
    rng = random.Random(73)
    rare = []
    for label in RARE:
        group = [r for r in labeled if r["weak_label"] == label]
        rare.extend(rng.sample(group, min(10, len(group))))
    rng.shuffle(rare)
    write_review(review / "rare_v2.csv", rare)
    write_review(review / "abstentions_v2.csv", pending)
    prior = {r["id"] for r in rare}
    with (review / "audit_v1.csv").open(encoding="utf-8-sig", newline="") as source:
        prior.update(r["id"] for r in csv.DictReader(source))
    pool = [r for r in eligible if r["id"] not in prior]
    audit = rng.sample(pool, min(100, len(pool)))
    write_review(review / "audit_v2.csv", audit)
    print(audit_score(review / "audit_v2.csv", audit))
    print("Original screened", Counter(r["reason"] for r in checked[:len(rows)]))
    print("Final screened", len(eligible), Counter(r["weak_label"] for r in eligible))
    print("Original pool", Counter(r["reason"] for r in initial))
    print("Added", Counter(r["weak_label"] for r in results[len(rows):]))
    print("Combined", len(labeled), Counter(r["weak_label"] for r in labeled))
    print("Rare review", len(rare))


if __name__ == "__main__":
    main()
