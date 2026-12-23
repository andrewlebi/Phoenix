import csv
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path

from training.collect import DATA, save_jsonl
from training.labels import LABELS
from training.sources import read_rows


PATTERNS = {
    "earnings_guidance": (
        r"(?:reports?|posts?) .{0,28}(?:quarterly loss|loss in q[1-4]|net loss|loss per share)",
        r"(?:reports?|posts?|announces?|records?) .{0,40}(?:earnings|revenues?|net income|profits?|eps)",
        r"(?:raises?|cuts?|lowers?|revises?|boosts?|withdraws?|updates?|reaffirms?) .{0,35}(?:guidance|earnings outlook|revenue forecast)",
        r"(?:earnings|net income|quarterly profits?|quarterly revenue) (?:beats?|misses?|rises?|falls?|surges?|drops?|jumps?|climbs?)",
    ),
    "analyst_ratings": (
        r"price targets?|target price|(?:raises?|lifts?|boosts?|cuts?|lowers?|elevates?|increases?) (?:its )?target (?:for|on|to)",
        r"(?:upgrades?|downgrades?|initiates? coverage|reiterates?|maintains?) .{0,45}(?:buy|sell|hold|outperform|neutral|overweight|underweight|rating)",
    ),
    "product_launch": (
        r"(?:launches|unveils|introduces|rolls out|debuts|releases|announces launch of) .{0,50}(?:product|platform|device|service|software|processor|chip|app|smartphone|iphone|model|vehicle|tool|suite|solution|system|feature|tablet|laptop|console|lineup)s?",
    ),
    "deals_partnerships": (
        r"(?:to acquire|acquires|acquired by|to merge with|merges with|partners with|teams up with|joins forces with)",
        r"(?:announces?|signs?|completes?|forms?|enters?|inks?|closes?|expands?) .{0,45}(?:acquisition|merger|partnership|joint venture|strategic alliance|takeover)",
    ),
    "legal_regulatory": (
        r"lawsuits?|antitrust|sues|sued|subpoena|court (?:rules|blocks|orders|strikes)|indicted|legal settlement",
        r"(?:sec|ftc|fda|doj|federal trade commission|justice department|regulators?|federal reserve) .{0,48}(?:probe|investigation|investigates|approves|approval|rejects|clearance|designation|rules?|regulations?|fines|charges|penalties|disclosures?|settlement|mandates|orders|restrictions|enforcement|guidelines|requirements)",
        r"(?:regulatory|fda) (?:approval|clearance|review|probe|scrutiny)|(?:fined|penalized) for",
    ),
    "leadership_insiders": (
        r"(?:ceo|cfo|cto|chief executive|chairman|director) .{0,30}(?:steps down|resigns|retires|to depart|to step down|sells|buys|purchases)",
        r"(?:appoints|names|hires|promotes|replaces) .{0,45}(?:ceo|cfo|cto|chief executive|chairman|director)",
        r"insiders? (?:sells?|buys?|purchases?|offloads?)",
    ),
    "capital_actions": (
        r"(?:share|stock) (?:buyback|repurchase|split|offering)s?|buyback (?:plan|program)|secondary offering",
        r"(?:raises?|increases?|boosts?|declares?|pays?|adjusts?|announces?|suspends?|cuts?|hikes?|approves?|reinstates?) .{0,30}(?:dividends?|buybacks?|repurchases?)",
        r"dividend (?:hike|increase|cut|payout|payment)",
    ),
    "conflict_geopolitics": (
        r"geopolitical tensions (?:drive|trigger|escalate|intensify|spark|fuel|push)|(?:imposes|announces|expands) .{0,16}sanctions on",
        r"ceasefire|invasion|airstrikes?|missile (?:attack|strike)|armed conflict|military (?:conflict|offensive|intervention|escalation)|naval blockade",
    ),
    "trade_tariffs": (
        r"tariffs?|export (?:controls?|restrictions?|bans?|limits?)|import (?:duties|duty|bans?)|trade (?:agreement|deal|war|pact|restrictions?)",
    ),
    "rates_economy": (
        r"(?:fed|federal reserve|fomc|central bank) .{0,50}(?:rates?|monetary policy|quantitative easing|bond purchases|treasury auction)",
        r"(?:inflation|unemployment|gdp|consumer prices?|payrolls?|jobless claims|retail sales|cpi) (?:rate )?(?:hits?|rises?|falls?|slows?|drops?|jumps?|climbs?|surges?|eases?|grows?|accelerates?)",
    ),
    "politics_government": (
        r"(?:congress|senate|house|president|lawmakers) .{0,40}(?:passes|pass|approves|rejects|signs|vetoes|bill|legislation|budget|funding|tax reform)",
        r"executive order|wins (?:the )?(?:presidential )?election|government shutdown",
    ),
    "technology_breakthrough": (
        r"(?:achieves?|demonstrates?|reports?|announces?|develops?) .{0,40}(?:breakthrough|quantum advantage|world record|scientific milestone)",
        r"breakthrough in (?:quantum|battery|fusion|semiconductor|ai|energy|computing)|researchers (?:discover|develop|demonstrate)",
    ),
    "general_news": (
        r"layoffs|job cuts|(?:cuts|eliminates|slashes) [\d,]+ jobs|files for bankruptcy|factory shutdown|production halt|store closures",
    ),
}
RULES = {name: re.compile(r"\b(?:" + "|".join(parts) + r")\b") for name, parts in PATTERNS.items()}


def classify(headline: str) -> dict:
    text = " ".join(unicodedata.normalize("NFKC", headline).casefold().split())
    text = re.sub(r"[-‐‑–—]", " ", text)
    if not text:
        raise ValueError("Empty headline")
    matches = [label for label, rule in RULES.items() if rule.search(text)]
    reason = "single_match" if len(matches) == 1 else "conflict" if matches else "no_match"
    if re.search(r"\b(?:denies|denied|rumou?rs?|speculation|not|unlikely)\b|[?]", text):
        reason = "uncertain"
    return {"matches": matches, "reason": reason,
            "weak_label": matches[0] if reason == "single_match" else None}


def evaluate(rows: list[dict]) -> list[dict]:
    seen = set()
    results = []
    for row in rows:
        if row["synthetic"] is not True or row["split"] or row["label"] or row["id"] in seen:
            raise ValueError("Expected distinct unlabeled synthetic candidates without splits.")
        seen.add(row["id"])
        results.append({"id": row["id"], "headline": row["headline"],
                        "label_source": "rules_v1", **classify(row["headline"])})
    return results


def write_review(path: Path, rows: list[dict]) -> None:
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as source:
            saved = [(r["id"], r["headline"]) for r in csv.DictReader(source)]
        if saved != [(r["id"], r["headline"]) for r in rows]:
            raise FileExistsError(f"Preserving different review set at {path}")
        return
    with path.open("x", encoding="utf-8-sig", newline="") as target:
        writer = csv.writer(target)
        writer.writerow(["id", "headline", "decision"])
        writer.writerows((r["id"], r["headline"], "") for r in rows)


def audit_score(path: Path, sample: list[dict]) -> str:
    predictions = {row["id"]: row["weak_label"] for row in sample}
    correct = reviewed = 0
    with path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            decision = row["decision"].strip()
            if decision in ("", "review"):
                continue
            if decision not in (*LABELS, "exclude"):
                raise ValueError(f"Unknown decision for {row['id']}")
            reviewed += 1
            correct += decision == predictions[row["id"]]
    if not reviewed:
        return "Audit precision pending"
    return f"Audit precision: {correct}/{reviewed} ({correct/reviewed:.1%}), reviewed {reviewed}/{len(sample)}"


def main() -> None:
    rows = read_rows(DATA / "processed" / "synthetic_us_candidates_10000.jsonl")
    results = evaluate(rows)
    labeled = [r for r in results if r["weak_label"]]
    pending = [r for r in results if not r["weak_label"]]
    folder = DATA / "processed" / "rules_v1"
    for name, records in (("weak_labels", labeled), ("abstentions", pending)):
        path = folder / f"{name}.jsonl"
        if not path.exists():
            save_jsonl(path, records)
        elif read_rows(path) != records:
            raise FileExistsError(f"Preserving existing results at {path}")
    review = DATA / "review"
    review.mkdir(parents=True, exist_ok=True)
    write_review(review / "abstentions_v1.csv", pending)
    sample = random.Random(42).sample(labeled, min(100, len(labeled)))
    audit = review / "audit_v1.csv"
    write_review(audit, sample)
    print(audit_score(audit, sample))
    print(f"Coverage: {len(labeled)}/{len(rows)} ({len(labeled)/len(rows):.2%})")
    print(Counter(r["reason"] for r in results))
    counts = Counter(r["weak_label"] for r in labeled)
    print({label: counts[label] for label in LABELS})


if __name__ == "__main__":
    main()
