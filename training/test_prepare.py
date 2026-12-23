import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from transformers import BertTokenizer

from training.prepare import LABELS, load_splits, make_loader


class PreparationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.manifest = {"label_order": LABELS}
        for i, name in enumerate(("train", "validation")):
            self.manifest[name] = {LABELS[i]: 1}
            row = {
                "id": name, "group_id": name, "headline": "company reports",
                "split": name, "synthetic": True, "label_id": i, "weak_label": LABELS[i],
            }
            (self.folder / f"{name}.jsonl").write_text(json.dumps(row), encoding="utf-8")
        (self.folder / "manifest.json").write_text(json.dumps(self.manifest), encoding="utf-8")

    def test_reject_bad_rows(self):
        path = self.folder / "validation.jsonl"
        row = json.loads(path.read_text(encoding="utf-8"))
        for change in ({"id": "train"}, {"group_id": "train"}, {"label_id": 0},
                       {"label_id": -1}, {"synthetic": False}, {"headline": " "}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                path.write_text(json.dumps(row | change), encoding="utf-8")
                load_splits(self.folder)

    def test_manifest(self):
        for change in ({"label_order": LABELS[::-1]}, {"train": {LABELS[0]: 2}}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                (self.folder / "manifest.json").write_text(
                    json.dumps(self.manifest | change), encoding="utf-8"
                )
                load_splits(self.folder)

    def test_batches(self):
        vocab = self.folder / "vocab.txt"
        vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\ncompany\nreports\n", encoding="utf-8")
        tokenizer = BertTokenizer(vocab_file=str(vocab))
        _, splits = load_splits(self.folder)
        rows = splits["train"] + splits["validation"]
        rows.append({"headline": "company " * 9, "label_id": 2})
        loader, stats = make_loader(rows, tokenizer, 2, False, 42)
        first, last = list(loader)
        self.assertEqual(stats["max_tokens"], 11)
        self.assertEqual(first["labels"].tolist(), [0, 1])
        self.assertEqual(first["attention_mask"].sum(1).tolist(), [4, 4])
        self.assertEqual(first["input_ids"].shape, (2, 8))
        self.assertEqual(last["input_ids"].shape, (1, 16))
        with self.assertRaises(ValueError):
            make_loader(rows, tokenizer, 2, False, 42, max_length=8)
