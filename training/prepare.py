import json
from collections import Counter
from itertools import islice
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
import transformers
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding

from training.labels import LABELS


ROOT = Path(__file__).resolve().parents[1]
REVISION = "8ccc9b6f36199bec6961081d44eb72fb3f7353f3"
CHECKPOINT = ROOT / "artifacts" / "deberta-v3-base" / REVISION
SPLITS = ROOT / "data" / "splits"


def load_splits(folder: Path = SPLITS) -> tuple[dict, dict[str, list[dict]]]:
    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    if tuple(manifest["label_order"]) != LABELS:
        raise ValueError("Label order differs from training.labels.")
    ids = set()
    groups = {}
    splits = {}
    for name in ("train", "validation"):
        rows = []
        with (folder / f"{name}.jsonl").open(encoding="utf-8") as source:
            for line, raw in enumerate(source, 1):
                row = json.loads(raw)
                label = row["label_id"]
                if (
                    row["synthetic"] is not True or row["split"] != name
                    or not row["headline"].strip() or not row["id"] or not row["group_id"]
                    or type(label) is not int or not 0 <= label < len(LABELS)
                    or row["weak_label"] != LABELS[label]
                ):
                    raise ValueError(f"Invalid example in {name} at line {line}.")
                if row["id"] in ids or groups.setdefault(row["group_id"], name) != name:
                    raise ValueError(f"Duplicate ID or shared story group in {name} at line {line}.")
                ids.add(row["id"])
                rows.append(row)
        if not rows or Counter(row["weak_label"] for row in rows) != manifest[name]:
            raise ValueError(f"Unexpected class counts in {name}.")
        splits[name] = rows
    return manifest, splits


def make_loader(rows: list[dict], tokenizer, batch_size: int, shuffle: bool,
                seed: int, max_length: int = 128) -> tuple[DataLoader, dict]:
    encoded = tokenizer([row["headline"] for row in rows], padding=False, truncation=False)
    lengths = sorted(map(len, encoded["input_ids"]))
    if lengths[-1] > max_length:
        raise ValueError("Review long headlines before truncating any input.")
    examples = [
        {"input_ids": tokens, "attention_mask": mask, "labels": row["label_id"]}
        for tokens, mask, row in zip(encoded["input_ids"], encoded["attention_mask"], rows, strict=True)
    ]
    loader = DataLoader(
        examples, batch_size=batch_size, shuffle=shuffle,
        generator=torch.Generator().manual_seed(seed),
        collate_fn=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8),
    )
    return loader, {
        "rows": len(rows), "median_tokens": median(lengths),
        "p95_tokens": lengths[(95 * len(lengths) - 1) // 100], "max_tokens": lengths[-1],
    }


def load_model():
    model, info = AutoModelForSequenceClassification.from_pretrained(
        CHECKPOINT, local_files_only=True, output_loading_info=True,
        id2label=dict(enumerate(LABELS)), label2id={label: i for i, label in enumerate(LABELS)},
        num_labels=len(LABELS),
    )
    if any(key.startswith("deberta.") for key in info["missing_keys"]) or info["mismatched_keys"]:
        raise ValueError("Incomplete pretrained encoder.")
    return model


@torch.inference_mode()
def benchmark(model, loader: DataLoader, device: torch.device, steps: int = 10) -> dict:
    model.eval()

    def forward(batch):
        inputs = {key: value.to(device) for key, value in batch.items()}
        output = model(**inputs)
        if output.logits.shape != (len(inputs["labels"]), len(LABELS)):
            raise ValueError("Unexpected classifier output shape.")
        return torch.isfinite(output.loss) & torch.isfinite(output.logits).all()

    if not len(loader) or steps < 1:
        raise ValueError("Benchmark needs at least one batch.")
    warmup = list(islice(loader, 8))
    first = warmup[0]
    if not torch.stack([forward(batch) for batch in warmup]).all().item():
        raise ValueError("Non-finite warmup output.")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    checks = []
    count = 0
    start = perf_counter()
    for batch in islice(loader, steps):
        checks.append(forward(batch))
        count += len(batch["labels"])
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    seconds = perf_counter() - start
    if not torch.stack(checks).all().item():
        raise ValueError("Non-finite model output.")
    return {
        "first_batch": {key: list(value.shape) for key, value in first.items()},
        "timed_rows": count, "seconds": round(seconds, 4),
        "headlines_per_second": round(count / seconds, 1),
        "peak_allocated_mib": round(torch.cuda.max_memory_allocated(device) / 2**20, 1)
        if device.type == "cuda" else None,
    }


def main() -> None:
    manifest, splits = load_splits()
    torch.manual_seed(manifest["seed"])
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True, use_fast=False)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model().to(device)
    if len(tokenizer) > model.get_input_embeddings().num_embeddings:
        raise ValueError("Tokenizer exceeds the model vocabulary.")
    report = {
        "revision": REVISION, "torch": torch.__version__, "transformers": transformers.__version__,
        "device": torch.cuda.get_device_name() if device.type == "cuda" else "cpu",
        "labels": LABELS, "seed": manifest["seed"],
    }
    for name, rows in splits.items():
        loader, stats = make_loader(rows, tokenizer, 32, name == "train", manifest["seed"])
        report[name] = {**stats, **benchmark(model, loader, device)}
    output = ROOT / "artifacts" / "day9" / "benchmark.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    result = json.dumps(report, indent=2)
    output.write_text(result + "\n", encoding="utf-8")
    print(result)


if __name__ == "__main__":
    main()
