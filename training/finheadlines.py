import argparse
import hashlib
import random
import re
from collections import Counter
from collections.abc import Iterable, Iterator

import httpx
import pyarrow.parquet as pq

from training.collect import DATA, normalize_headline, save_jsonl
from training.sources import read_rows


SOURCE = "https://huggingface.co/datasets/nvidia/FinHeadlineMix"
REVISION = "6bd6a9e004ccd28391654b6ac6df9f64b4a29882"
SHA256 = "1c7383c5b4d20080b1eb7c7f1a79c9fcad18b3be047574bdccdb92f7bb7f2a13"
US = re.compile(
    r"\b(?:U\.?S\.?A?|United States|Federal Reserve|Fed|FOMC|Nasdaq|NYSE|S&P 500|"
    r"Dow Jones|White House|Wall Street|Congress|Pentagon|SEC|FTC|FDA|"
    r"JPMorgan|JP Morgan|Microsoft|Apple|Nvidia|Amazon|Alphabet|Meta Platforms|"
    r"Tesla|Intel|AMD|Broadcom|Qualcomm|Netflix|Walmart|Home Depot|Boeing|"
    r"ExxonMobil|Chevron|Pfizer|Eli Lilly|Johnson & Johnson|Ford Motor|"
    r"General Motors|Coca-Cola|PepsiCo|Bank of America|Citigroup|Disney)\b", re.I
)
TOPICS = {
    "conflict": r"geopolit|ceasefire|military|armed conflict|missile|invasion|warfare",
    "trade": r"tariff|export (control|ban|restrict)|trade (deal|war|agreement)|import duty",
    "policy": r"legislation|election|white house|congress|senate|executive order",
    "management": r"\b(ceo|cfo|cto|insider)\b|resigns|steps down",
    "science": r"breakthrough|milestone|clinical trial|quantum",
    "oversight": r"lawsuit|antitrust|regulat|settlement|investigation|fines",
    "deals": r"acqui|merger|partner|joint venture|takeover",
    "products": r"launch|unveil|introduces|rolls out",
    "economy": r"inflation|unemployment|payroll|federal reserve|\bfed\b|gdp|interest rate",
    "capital": r"dividend|repurchase|buyback|share offering|stock split",
    "analysts": r"price target|upgrades|downgrades|rating|overweight|underweight",
    "results": r"earnings|revenue|guidance|net income|\beps\b",
}
CUES = re.compile("|".join(f"(?P<{key}>{pattern})" for key, pattern in TOPICS.items()), re.I)


def corpus() -> Iterator[dict]:
    path = DATA / "raw" / "finheadlinemix.parquet"
    if not path.exists():
        url = f"{SOURCE}/resolve/{REVISION}/data/train-00000-of-00001.parquet"
        response = httpx.get(url, timeout=60, follow_redirects=True)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != SHA256:
            raise ValueError("Unexpected FinHeadlineMix download.")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("xb") as output:
            output.write(response.content)
    if hashlib.sha256(path.read_bytes()).hexdigest() != SHA256:
        raise ValueError("Cached FinHeadlineMix checksum mismatch.")
    for batch in pq.ParquetFile(path).iter_batches(batch_size=8192, columns=["id", "headline"]):
        yield from batch.to_pylist()


def sample(records: Iterable[dict], target: int = 10000) -> list[dict]:
    if target <= 0:
        raise ValueError("Sample size must be positive.")
    rng = random.Random(42)
    groups = {name: [] for name in [*TOPICS, "other"]}
    seen = set()
    for item in records:
        title = item["headline"]
        if not US.search(title):
            continue
        key = re.sub(r"\d+(?:[,.]\d+)*", "#", normalize_headline(title))
        if key in seen:
            continue
        seen.add(key)
        match = CUES.search(title)
        cue = match.lastgroup if match else "other"
        groups[cue].append(item)
    for pool in groups.values():
        rng.shuffle(pool)
    selected = []
    while len(selected) < target and any(groups.values()):
        for cue, pool in groups.items():
            if not pool:
                continue
            item = pool.pop()
            selected.append({
                "id": "finmix-" + item["id"],
                "headline": item["headline"],
                "source": "NVIDIA FinHeadlineMix",
                "source_url": SOURCE,
                "revision": REVISION,
                "license": "CC BY 4.0",
                "license_url": "https://creativecommons.org/licenses/by/4.0/",
                "attribution": "Dhruv Desai and Lavinia Ghita, NVIDIA (2026). Filtered sample, original text.",
                "synthetic": True,
                "published_at": None,
                "sampling_cue": cue,
                "label": None,
                "split": None,
            })
            if len(selected) == target:
                break
    rng.shuffle(selected)
    return selected


def prepare(target: int) -> None:
    rows = sample(corpus(), target)
    if len(rows) != target:
        raise ValueError(f"Only {len(rows):,} candidates available for {target:,} requested.")
    titles = {normalize_headline(row["headline"]) for row in rows}
    if len(titles) != target or len({r["id"] for r in rows}) != target:
        raise ValueError("Duplicate candidate IDs or titles.")
    folder = DATA / "processed"
    for review in ("us_issuer_candidates.jsonl", "us_business_review.jsonl"):
        if (folder / review).exists():
            if any(normalize_headline(r["headline"]) in titles for r in read_rows(folder / review)):
                raise ValueError(f"Candidate overlaps real headlines in {review}")
    suffix = "" if target == 2300 else f"_{target}"
    path = folder / f"synthetic_us_candidates{suffix}.jsonl"
    if not path.exists():
        save_jsonl(path, rows)
    elif read_rows(path) != rows:
        raise FileExistsError(f"Preserving changed file {path}")
    print(len(rows), Counter(row["sampling_cue"] for row in rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=10000)
    prepare(parser.parse_args().size)
