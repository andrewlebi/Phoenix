import argparse
import json
from pathlib import Path
from shutil import copy2

import torch
from peft import PeftModel
from transformers import AutoTokenizer

from training.prepare import CHECKPOINT, LABELS, REVISION, load_model, load_splits, make_loader
from training.train import BASE, evaluate, save_json


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load_classifier(folder: Path):
    metadata = read(folder / "metadata.json")
    adapter = read(folder / "adapter_config.json")
    if (tuple(metadata["labels"]) != LABELS or metadata["revision"] != REVISION
            or adapter["revision"] != REVISION or adapter["base_model_name_or_path"] != BASE):
        raise ValueError("Classifier version or label order mismatch.")
    tokenizer = AutoTokenizer.from_pretrained(folder, local_files_only=True, use_fast=False)
    model = PeftModel.from_pretrained(load_model(), folder, local_files_only=True).cpu().eval()
    return model, tokenizer


def training_summary(run: dict, original_size: int) -> str:
    count = run.get("train_rows", original_size)
    if run.get("augmented"):
        return f"It trained on {count:,} synthetic headlines including assistant-authored examples."
    return f"It trained on {count:,} synthetic headlines labeled by rules."


def export(folder: Path) -> None:
    run = read(folder / "run.json")
    best = max(run["history"], key=lambda row: row["macro_f1"])
    if best["epoch"] != run["best_epoch"]:
        raise ValueError("Inconsistent checkpoint selection.")
    source = folder / f"epoch-{best['epoch']}"
    saved = read(source / "validation.json")
    output = folder / "classifier"
    output.mkdir(exist_ok=False)
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        copy2(source / name, output / name)
    AutoTokenizer.from_pretrained(source, local_files_only=True, use_fast=False).save_pretrained(output)
    copy2(CHECKPOINT / "README.md", output / "BASE_MODEL.md")
    save_json(output / "metadata.json", run)
    model, tokenizer = load_classifier(output)
    _, splits = load_splits()
    loader, _ = make_loader(splits["validation"], tokenizer, run["batch_size"], False, run["seed"])
    scores, predictions = evaluate(model, loader, "cpu")
    matches = sum(a == b for a, b in zip(saved["predictions"], predictions, strict=True))
    scores["gpu_prediction_matches"] = matches
    scores["rows"] = len(predictions)
    save_json(output / "cpu_validation.json", scores)
    print("CPU matches", matches, len(predictions), "macro-F1", scores["macro_f1"])
    if matches != len(predictions):
        raise ValueError("Review CPU and GPU differences before using the export.")
    card = f"""# Phoenix financial event classifier

Version {run['version']} uses LoRA adapters, a pooler and a 13-class head for
[{BASE}](https://huggingface.co/{BASE}/tree/{REVISION}) (MIT). Load the pinned
base separately with training.export.load_classifier. Label order is in metadata.json.

The model assigns one primary event to an English financial headline.
{training_summary(run, len(splits['train']))}
Phoenix sampled, grouped and weakly labeled titles from
[FinHeadlineMix](https://huggingface.co/datasets/nvidia/FinHeadlineMix/tree/6bd6a9e004ccd28391654b6ac6df9f64b4a29882)
by Dhruv Desai and Lavinia Ghita, NVIDIA (2026), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

Epoch {best['epoch']} achieved {best['accuracy']:.2%} accuracy and {best['macro_f1']:.4f}
macro-F1 on {len(predictions)} synthetic validation examples used for selection.
CPU predictions matched all saved validation predictions. See cpu_validation.json
for per-class support and the confusion matrix (true rows, predicted columns).

No independent real-world test has been performed. Rare categories have limited
support and rule errors can transfer to the model. Use for development only.
No price forecasts or investment recommendations.
"""
    (output / "README.md").write_text(card, encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    torch.set_num_threads(min(8, torch.get_num_threads()))
    export(parser.parse_args().folder)
