import argparse
import csv
from pathlib import Path

import torch

from training.compare import frozen_rows, scores
from training.export import load_classifier, read
from training.prepare import make_loader
from training.train import save_json


def selective(actual, predictions, confidence, threshold: float) -> dict:
    if not 0 <= threshold <= 1 or not actual:
        raise ValueError("Expected a valid threshold and at least one reference.")
    kept = []
    for a, p, c in zip(actual, predictions, confidence, strict=True):
        if not 0 <= c <= 1:
            raise ValueError("Invalid confidence.")
        if c >= threshold:
            kept.append(a == p)
    return {
        "answered": len(kept), "coverage": len(kept) / len(actual),
        "correct": sum(kept), "errors": len(kept) - sum(kept),
        "accuracy": sum(kept) / len(kept) if kept else None,
    }


@torch.inference_mode()
def measure(folder: Path, classifier: Path) -> dict:
    digest, rows = frozen_rows(folder)
    metadata = read(classifier / "metadata.json")
    model, tokenizer = load_classifier(classifier)
    loader, _ = make_loader(rows, tokenizer, 32, False, 42)
    predictions, confidence = [], []
    for batch in loader:
        logits = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]).logits
        values, indices = logits.softmax(dim=-1).max(dim=-1)
        predictions.extend(indices.tolist())
        confidence.extend(values.tolist())
    actual = [row["label_id"] for row in rows]
    with (folder / "results" / "predictions.csv").open(encoding="utf-8") as stream:
        original = {row["id"]: int(row["model"]) for row in csv.DictReader(stream)}
    if read(folder / "results" / "metrics.json")["digest"] != digest:
        raise ValueError("Development selection differs from baseline.")
    previous = [original[row["id"]] for row in rows]
    report = scores(actual, predictions)
    report.update(
        version=metadata["version"], digest=digest,
        gained=[r["item"] for r, a, b, p in zip(rows, actual, previous, predictions, strict=True)
                if b != a and p == a],
        lost=[r["item"] for r, a, b, p in zip(rows, actual, previous, predictions, strict=True)
              if b == a and p != a],
        thresholds={str(t): selective(actual, predictions, confidence, t)
                    for t in (0, 0.5, 0.7, 0.8, 0.9, 0.95)},
        predictions={r["id"]: [p, c] for r, p, c in zip(rows, predictions, confidence, strict=True)},
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("classifiers", type=Path, nargs="+")
    args = parser.parse_args()
    torch.set_num_threads(min(8, torch.get_num_threads()))
    for path in args.classifiers:
        result = measure(args.folder, path)
        target = args.folder / "results" / (result["version"] + ".json")
        if target.exists():
            raise FileExistsError(target)
        save_json(target, result)
        print(result["version"], result["correct"], result["macro_f1_supported"],
              result["kappa"], result["gained"], result["lost"])
        print([(k, v["correct"], v["answered"]) for k, v in result["thresholds"].items()])
