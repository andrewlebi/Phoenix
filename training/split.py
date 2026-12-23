import csv
import hashlib
import json
import os
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from training.collect import DATA, normalize_headline
from training.labels import LABELS
from training.sources import read_rows


MODEL = "BAAI/bge-small-en-v1.5"
THRESHOLD = 0.90


def embeddings(rows: list[dict]) -> np.ndarray:
    titles = [row["headline"] for row in rows]
    fingerprint = hashlib.sha256(json.dumps([MODEL, titles]).encode()).hexdigest()[:20]
    cache = DATA / "processed" / f"split_vectors_{fingerprint}.npy"
    if cache.exists():
        vectors = np.load(cache, allow_pickle=False)
    else:
        os.environ["HF_HUB_OFFLINE"] = "1"
        from fastembed import TextEmbedding

        model = TextEmbedding(model_name=MODEL, local_files_only=True, threads=6)
        vectors = np.asarray(list(model.embed(titles, batch_size=64)), dtype=np.float32)
    if vectors.shape != (len(rows), 384) or not np.isfinite(vectors).all():
        raise ValueError("Invalid BGE vectors")
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Empty vector")
    if not cache.exists():
        with cache.open("xb") as output:
            np.save(output, vectors, allow_pickle=False)
    return vectors / norms


def group_rows(rows: list[dict], vectors: np.ndarray) -> dict[str, list[dict]]:
    if len(rows) != len(vectors) or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Expected distinct IDs and one vector per row")
    parents = list(range(len(rows)))

    def root(i):
        while i != parents[i]:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i

    def join(i, j):
        left, right = root(i), root(j)
        parents[max(left, right)] = min(left, right)

    seen = {}
    for i, row in enumerate(rows):
        key = normalize_headline(row["headline"])
        join(i, seen.setdefault(key, i))
    for start in range(0, len(rows), 256):
        scores = vectors[start:start + 256] @ vectors.T
        for i, similarities in enumerate(scores, start):
            for j in np.flatnonzero(similarities[:i] >= THRESHOLD):
                join(i, int(j))
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[rows[root(i)]["id"]].append(row)
    return dict(groups)


def counts(rows: list[dict]) -> Counter:
    return Counter(r["weak_label"] for r in rows)


def partition(groups: dict, reserved: set[str]) -> tuple[list, list]:
    total = sum((counts(group) for group in groups.values()), Counter())
    if set(total) != set(LABELS):
        raise ValueError("Expected all 13 categories")
    targets = {k: max(1, round(v / 10)) for k, v in total.items()}
    current = Counter()
    train, validation = [], []
    items = list(groups.items())
    random.Random(42).shuffle(items)
    for group_id, group in sorted(items, key=lambda pair: -len(pair[1])):
        per_class = counts(group)
        allowed = all(
            n <= max(1, targets[k] // 5) and current[k] + n <= min(targets[k], total[k] - 1)
            for k, n in per_class.items()
        )
        if allowed and not any(r["id"] in reserved for r in group):
            split = "validation"
            current.update(per_class)
        else:
            split = "train"
        output = train if split == "train" else validation
        for row in group:
            output.append({"id": row["id"], "headline": row["headline"],
                           "weak_label": row["weak_label"], "label_id": LABELS.index(row["weak_label"]),
                           "label_source": "rules_v2", "synthetic": True,
                           "group_id": group_id, "split": split})
    if set(current) != set(LABELS):
        raise ValueError("Insufficient independent validation groups")
    for split_rows in (train, validation):
        random.Random(42).shuffle(split_rows)
    return train, validation


def weights(train: list[dict]) -> dict:
    freq = counts(train)
    return {label: len(train) / (len(LABELS) * freq[label]) for label in LABELS}


def check_overlap(rows, vectors, train, validation, reserved):
    indices = {r["id"]: i for i, r in enumerate(rows)}
    train_ids = {r["id"] for r in train}
    valid_ids = {r["id"] for r in validation}
    if (train_ids & valid_ids or valid_ids & reserved or train_ids | valid_ids != set(indices)
            or len(train) + len(validation) != len(rows)):
        raise ValueError("Duplicate, missing or reserved IDs in splits")
    for field in ("group_id", "headline"):
        if {normalize_headline(r[field]) for r in train} & {normalize_headline(r[field]) for r in validation}:
            raise ValueError(f"Shared {field}")
    left = vectors[[indices[r["id"]] for r in train]]
    right = vectors[[indices[r["id"]] for r in validation]]
    closest = float(np.max(left @ right.T))
    if closest >= THRESHOLD:
        raise ValueError("Similar headlines across splits")
    return closest


def prepare_review(path: Path, records: list[dict]) -> None:
    fields = ("id", "headline", "source_url", "rights_status", "relevance", "story_id", "decision")
    if path.exists():
        with path.open(encoding="utf-8-sig", newline="") as source:
            saved = list(csv.DictReader(source))
        if sorted((r["id"], r["headline"]) for r in saved) != sorted(
            (r["id"], r["headline"]) for r in records
        ):
            raise FileExistsError(f"Preserving different review file at {path}")
        return
    with path.open("x", encoding="utf-8-sig", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def save(path: Path, text: str) -> None:
    if path.exists():
        if path.read_text(encoding="utf-8") != text:
            raise FileExistsError(f"Preserving existing file {path}")
        return
    with path.open("x", encoding="utf-8", newline="") as output:
        output.write(text)


def main() -> None:
    folder = DATA / "processed"
    rows = read_rows(folder / "rules_v2" / "screened.jsonl")
    sources = read_rows(folder / "synthetic_us_candidates_10000.jsonl")
    sources.extend(read_rows(folder / "rules_v2" / "additional_candidates.jsonl"))
    synthetic = {r["id"]: r["headline"] for r in sources if r["synthetic"] is True and not r["split"]}
    if any(r["label_source"] != "rules_v2" or synthetic.get(r["id"]) != r["headline"] for r in rows):
        raise ValueError("Unverified synthetic input")
    real = read_rows(folder / "us_business_review.jsonl") + read_rows(folder / "us_issuer_candidates.jsonl")
    if len({r["id"] for r in real}) != len(real) or {r["id"] for r in real} & synthetic.keys():
        raise ValueError("Real review IDs must be unique and separate")
    if {normalize_headline(r["headline"]) for r in real} & {normalize_headline(r["headline"]) for r in rows}:
        raise ValueError("Real review title overlap")
    reserved = set()
    for name in ("audit_v1", "rare_v2"):
        with (DATA / "review" / f"{name}.csv").open(encoding="utf-8-sig", newline="") as source:
            reserved.update(r["id"] for r in csv.DictReader(source))
    vectors = embeddings(rows)
    groups = group_rows(rows, vectors)
    train, validation = partition(groups, reserved)
    report = {
        "model": MODEL, "threshold": THRESHOLD, "seed": 42,
        "groups": len(groups), "largest_group": max(map(len, groups.values())),
        "max_cross_similarity": check_overlap(rows, vectors, train, validation, reserved),
        "train": counts(train), "validation": counts(validation),
        "label_order": LABELS, "training_weights": weights(train),
        "real_review_pending": len(real),
    }
    dest = DATA / "splits"
    dest.mkdir(exist_ok=True)
    for name, records in (("train", train), ("validation", validation)):
        save(dest / f"{name}.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))
    save(dest / "manifest.json", json.dumps(report, indent=2) + "\n")
    prepare_review(DATA / "review" / "real_evaluation.csv", real)
    print(len(train), len(validation), report)


if __name__ == "__main__":
    main()
