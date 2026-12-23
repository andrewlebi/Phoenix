import argparse
import json
from collections import Counter
from datetime import datetime, timezone
from math import ceil
from pathlib import Path
from time import perf_counter

import torch
from peft import LoraConfig, TaskType, get_peft_model
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.nn import functional as F
from transformers import AutoTokenizer

from training.prepare import CHECKPOINT, LABELS, REVISION, ROOT, load_model, load_splits, make_loader


EPOCHS = 4
BATCH = 32
LR = 2e-4
DECAY = 0.01
BASE = "microsoft/deberta-v3-base"


def save_json(path: Path, data: dict) -> None:
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def configure_model(base):
    config = LoraConfig(
        task_type=TaskType.SEQ_CLS, r=16, lora_alpha=32, lora_dropout=0.1,
        target_modules=["query_proj", "value_proj"], modules_to_save=["pooler", "classifier"],
    )
    model = get_peft_model(base, config)
    config.base_model_name_or_path = BASE
    config.revision = REVISION
    return model


def parameter_groups(model) -> dict:
    groups = {"adapter": [], "pooler": [], "classifier": []}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if ".lora_" in name:
            groups["adapter"].append(param)
        elif ".pooler.modules_to_save." in name:
            groups["pooler"].append(param)
        elif ".classifier.modules_to_save." in name:
            groups["classifier"].append(param)
        else:
            raise ValueError(f"Unexpected trainable parameter {name}")
    if not all(groups.values()):
        raise ValueError("Missing trainable parameters.")
    return groups


def rate_factor(step: int, total: int) -> float:
    warmup = ceil(total * 0.1)
    if step < warmup:
        return (step + 1) / warmup
    return max(0, total - step) / (total - warmup + 1)


def metrics(targets: list[int], predictions: list[int]) -> dict:
    ids = list(range(len(LABELS)))
    report = classification_report(
        targets, predictions, labels=ids, target_names=list(LABELS), output_dict=True, zero_division=0
    )
    return {
        "accuracy": accuracy_score(targets, predictions), "macro_f1": report["macro avg"]["f1-score"],
        "per_class": {label: report[label] for label in LABELS},
        "confusion_matrix": confusion_matrix(targets, predictions, labels=ids).tolist(),
    }


@torch.inference_mode()
def evaluate(model, loader, device: str) -> tuple[dict, list[int]]:
    model.eval()
    targets, predictions = [], []
    loss = 0.0
    for batch in loader:
        labels = batch["labels"].to(device)
        logits = model(input_ids=batch["input_ids"].to(device),
                       attention_mask=batch["attention_mask"].to(device)).logits
        if not torch.isfinite(logits).all():
            raise ValueError("Non-finite validation logits.")
        loss += F.cross_entropy(logits, labels, reduction="sum").item()
        targets.extend(labels.tolist())
        predictions.extend(logits.argmax(1).tolist())
    return {**metrics(targets, predictions), "loss": loss / len(targets)}, predictions


def train_epoch(model, loader, optimizer, scheduler, weights, groups, bf16, verify):
    model.train()
    numerator = denominator = 0.0
    for batch in loader:
        labels = batch["labels"].cuda()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16):
            logits = model(input_ids=batch["input_ids"].cuda(),
                           attention_mask=batch["attention_mask"].cuda()).logits
            loss = F.cross_entropy(logits, labels, weight=weights)
        if not torch.isfinite(loss):
            raise ValueError("Non-finite training loss.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if verify:
            before = {key: [p.detach().clone() for p in params] for key, params in groups.items()}
        optimizer.step()
        scheduler.step()
        if verify:
            for key, params in groups.items():
                if not any(not torch.equal(p, old) for p, old in zip(params, before[key], strict=True)):
                    raise ValueError(f"No update detected in {key}")
            del before
            print("First batch updated adapters, pooler and classifier.", flush=True)
            verify = False
        mass = weights[labels].sum().item()
        numerator += loss.item() * mass
        denominator += mass
    return numerator / denominator


def class_weights(rows: list[dict]) -> dict:
    counts = Counter(row["label_id"] for row in rows)
    if set(counts) != set(range(len(LABELS))):
        raise ValueError("Every training class needs examples.")
    return {name: len(rows) / (len(LABELS) * counts[i]) for i, name in enumerate(LABELS)}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", choices=("original", "sqrt"), default="original")
    parser.add_argument("--augment", action="store_true")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Run training in the CUDA environment.")
    manifest, splits = load_splits()
    if args.augment:
        from training.augment import augment
        splits["train"] = augment(splits)
        manifest["training_weights"] = class_weights(splits["train"])
    if args.weights == "sqrt":
        manifest["training_weights"] = {k: v ** 0.5 for k, v in manifest["training_weights"].items()}
    seed = manifest["seed"]
    torch.manual_seed(seed)
    bf16 = torch.cuda.is_bf16_supported()
    tokenizer = AutoTokenizer.from_pretrained(CHECKPOINT, local_files_only=True, use_fast=False)
    train, _ = make_loader(splits["train"], tokenizer, BATCH, True, seed)
    validation, _ = make_loader(splits["validation"], tokenizer, BATCH, False, seed)
    weights = torch.tensor([manifest["training_weights"][label] for label in LABELS], device="cuda")
    if not torch.isfinite(weights).all() or not (weights > 0).all():
        raise ValueError("Invalid class weights.")
    model = configure_model(load_model()).cuda()
    groups = parameter_groups(model)
    params = [p for values in groups.values() for p in values]
    optimizer = torch.optim.AdamW(params, lr=LR, weight_decay=DECAY)
    total = EPOCHS * len(train)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: rate_factor(step, total))
    version = datetime.now(timezone.utc).strftime("deberta-%Y%m%dT%H%M%SZ")
    folder = ROOT / "artifacts" / "day9" / version
    folder.mkdir(parents=True, exist_ok=False)
    counts = {key: sum(p.numel() for p in values) for key, values in groups.items()}
    counts["trainable"] = sum(counts.values())
    counts["frozen"] = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    print(folder, counts, "BF16", bf16, flush=True)
    run = {
        "version": version, "base": BASE, "revision": REVISION, "labels": LABELS,
        "parameters": counts, "batch_size": BATCH, "lr": LR, "weight_decay": DECAY,
        "bf16": bf16, "seed": seed, "device": torch.cuda.get_device_name(),
        "training_weights": manifest["training_weights"], "history": [],
        "weight_mode": args.weights, "augmented": args.augment, "train_rows": len(splits["train"]),
        "evaluation": "Synthetic weak-label validation only",
    }
    best = -1
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1, EPOCHS + 1):
        start = perf_counter()
        loss = train_epoch(model, train, optimizer, scheduler, weights, groups, bf16, epoch == 1)
        scores, predictions = evaluate(model, validation, "cuda")
        row = {
            "epoch": epoch, "updates": scheduler.last_epoch, "weighted_train_loss": loss,
            "validation_loss": scores["loss"], "accuracy": scores["accuracy"],
            "macro_f1": scores["macro_f1"], "seconds": round(perf_counter() - start, 2),
        }
        print(row, flush=True)
        run["history"].append(row)
        run["peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        if scores["macro_f1"] > best:
            best = scores["macro_f1"]
            run["best_epoch"] = epoch
            path = folder / f"epoch-{epoch}"
            model.save_pretrained(path, safe_serialization=True, save_embedding_layers=False)
            tokenizer.save_pretrained(path)
            save_json(path / "validation.json", {**scores, "predictions": predictions})
        save_json(folder / "run.json", run)


if __name__ == "__main__":
    main()
