import argparse
import csv
import json
from hashlib import sha256
from pathlib import Path

from training.labels import LABELS


def frozen_rows(folder: Path) -> tuple[str, list[dict]]:
    content = (folder / "frozen.csv").read_bytes()
    digest = sha256(content).hexdigest()
    if digest != (folder / "frozen.sha256").read_text().strip():
        raise ValueError("The reviewed file changed after selection.")
    rows = list(csv.DictReader(content.decode("utf-8-sig").splitlines(keepends=True)))
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate source IDs.")
    selected = [row for row in rows if row["status"] == "include"]
    if not selected:
        raise ValueError("No eligible examples.")
    for row in selected:
        if row["prior_log"] or not row["license_url"] or not row["headline"].strip():
            raise ValueError("Unresolved example.")
        row["label_id"] = int(row["decision"])
        if row["label_id"] not in range(len(LABELS)):
            raise ValueError("Invalid reference label.")
    return digest, selected


def baseline(rows: list[dict]) -> dict:
    from training.quality import revised, screen

    predictions = {}
    for row in rows:
        title = row["headline"]
        result = screen({"headline": title, **revised(title)})
        label = result["weak_label"]
        predictions[row["id"]] = LABELS.index(label) if label is not None else None
    return predictions


def scores(actual: list[int], predicted: list[int]) -> dict:
    from sklearn.metrics import cohen_kappa_score
    from training.train import metrics

    if not actual:
        return {}
    result = metrics(actual, predicted)
    result["macro_f1_all_labels"] = result.pop("macro_f1")
    supported = [v["f1-score"] for v in result["per_class"].values() if v["support"]]
    result["macro_f1_supported"] = sum(supported) / len(supported)
    result["kappa"] = float(cohen_kappa_score(actual, predicted)) if len(set(actual + predicted)) > 1 else None
    result["count"] = len(actual)
    result["correct"] = sum(a == b for a, b in zip(actual, predicted, strict=True))
    return result


def compare(actual: list[int], model: list[int], rules: list[int | None]) -> dict:
    covered = [(a, m, r) for a, m, r in zip(actual, model, rules, strict=True) if r is not None]
    references = [a for a, _, _ in covered]
    return {
        "coverage": len(covered) / len(actual),
        "model_all": scores(actual, model),
        "model_covered": scores(references, [m for _, m, _ in covered]),
        "rules_covered": scores(references, [r for _, _, r in covered]),
    }


def evaluate_export(folder: Path, classifier: Path, digest: str, rows: list[dict]) -> None:
    import torch
    from training.export import load_classifier, read
    from training.prepare import make_loader
    from training.train import evaluate, save_json

    saved = read(folder / "rules.json")
    if saved["digest"] != digest or set(saved["predictions"]) != {row["id"] for row in rows}:
        raise ValueError("Baseline belongs to another selection.")
    rules = [saved["predictions"][row["id"]] for row in rows]
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model, tokenizer = load_classifier(classifier)
    loader, _ = make_loader(rows, tokenizer, 32, False, 42)
    _, predictions = evaluate(model, loader, "cpu")
    report = compare([row["label_id"] for row in rows], predictions, rules)
    report.update(digest=digest, labels=LABELS, version=read(classifier / "metadata.json")["version"])
    output = folder / "results"
    output.mkdir(exist_ok=False)
    save_json(output / "metrics.json", report)
    with (output / "predictions.csv").open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["item", "id", "reference", "model", "rules"])
        for row, model_id, rule_id in zip(rows, predictions, rules, strict=True):
            writer.writerow([row["item"], row["id"], row["label_id"], model_id, rule_id])
    for key in ("model_all", "model_covered", "rules_covered"):
        result = report[key]
        print(key, {k: v for k, v in result.items() if k not in ("per_class", "confusion_matrix")})
        if result:
            with (output / f"{key}.csv").open("x", newline="", encoding="utf-8") as stream:
                writer = csv.writer(stream)
                writer.writerow(["reference/predicted", *LABELS])
                for label, counts in zip(LABELS, result["confusion_matrix"], strict=True):
                    writer.writerow([label, *counts])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--classifier", type=Path)
    args = parser.parse_args()
    digest, rows = frozen_rows(args.folder)
    if args.classifier:
        evaluate_export(args.folder, args.classifier, digest, rows)
    else:
        payload = {"digest": digest, "predictions": baseline(rows)}
        with (args.folder / "rules.json").open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2)
