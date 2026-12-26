"""Offline CPU worker. Exchange only titles and predictions with the import process."""

import json
import sys

import torch

from training.export import load_classifier, read
from training.prepare import ROOT, LABELS


@torch.inference_mode()
def predict(titles: list[str], version: str) -> list[dict]:
    folder = ROOT / "artifacts" / "day9" / version / "classifier"
    if read(folder / "metadata.json")["version"] != version:
        raise ValueError("Unexpected event model")
    torch.set_num_threads(min(8, torch.get_num_threads()))
    model, tokenizer = load_classifier(folder)
    results = []
    for start in range(0, len(titles), 32):
        batch = tokenizer(
            titles[start : start + 32],
            padding=True,
            pad_to_multiple_of=8,
            truncation=True,
            max_length=128,
            return_tensors="pt",
        )
        logits = model(
            input_ids=batch.input_ids, attention_mask=batch.attention_mask
        ).logits
        scores, classes = logits.softmax(dim=-1).max(dim=-1)
        for index, score in zip(classes.tolist(), scores.tolist(), strict=True):
            results.append(
                {
                    "event_model": version,
                    "event_label": LABELS[index],
                    "event_confidence": score,
                }
            )
    return results


if __name__ == "__main__":
    request = json.load(sys.stdin)
    json.dump(
        predict(request["titles"], request["version"]), sys.stdout, allow_nan=False
    )
