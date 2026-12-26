"""Run once per frozen release on original synthetic cases. Requires the local export."""

import json
import re
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

from phoenix.ingestion.events import predict_events  # noqa: E402
from phoenix.models.events import LABELS, classify, rule_label  # noqa: E402
from training.augment import EXAMPLES  # noqa: E402


def normalized(title: str) -> str:
    return re.sub(r"[^a-z0-9]", "", title.casefold())


def evaluate() -> None:
    cases = json.loads(
        Path(__file__).with_name("event_holdout.json").read_text(encoding="utf-8")
    )
    reference = [label for label in cases for _ in cases[label]]
    titles = [title for rows in cases.values() for title in rows]
    seen = {normalized(title) for rows in EXAMPLES.values() for title in rows}
    for split in ("train", "validation"):
        with (ROOT / "data" / "splits" / f"{split}.jsonl").open(
            encoding="utf-8"
        ) as stream:
            seen.update(normalized(json.loads(line)["headline"]) for line in stream)
    keys = set(map(normalized, titles))
    if keys & seen or len(keys) != len(titles) or set(cases) != set(LABELS):
        raise ValueError("Check evaluation overlap or missing categories")
    predictions = predict_events(titles)
    selected = [
        classify(dict(row, headline=title))
        for row, title in zip(predictions, titles, strict=True)
    ]
    print("Model decisions", sum(method == "DeBERTa" for _, method in selected))
    for name, labels in (
        ("Rules", [rule_label(title) for title in titles]),
        ("DeBERTa", [row["event_label"] for row in predictions]),
        ("Dashboard", [label for label, _ in selected]),
    ):
        pairs = list(zip(labels, reference, strict=True))
        f1 = [
            2
            * pairs.count((label, label))
            / (reference.count(label) + labels.count(label))
            for label in LABELS
        ]
        print(
            name,
            sum(a == b for a, b in pairs),
            "/",
            len(pairs),
            "macro-F1",
            round(mean(f1), 4),
        )


if __name__ == "__main__":
    evaluate()
