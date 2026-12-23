import unittest
from tempfile import TemporaryDirectory

import torch
from peft import PeftModel
from transformers import DebertaV2Config, DebertaV2ForSequenceClassification

from training.export import training_summary
from training.prepare import LABELS
from training.train import configure_model, metrics, parameter_groups, rate_factor


class TrainingTests(unittest.TestCase):
    def test_export_uses_actual_run_size(self):
        run = {"augmented": True, "train_rows": 6050}
        self.assertIn("6,050", training_summary(run, 6007))
        self.assertIn("assistant-authored", training_summary(run, 6007))
        self.assertIn("6,007", training_summary({}, 6007))

    def test_schedule(self):
        rates = [rate_factor(i, 752) for i in range(753)]
        self.assertGreater(rates[0], 0)
        self.assertEqual(rates[75], 1)
        self.assertEqual(rates[:76], sorted(rates[:76]))
        self.assertEqual(rates[75:], sorted(rates[75:], reverse=True))
        self.assertEqual(rates[-1], 0)

    def test_matrix_orientation(self):
        scores = metrics([0, 0, 1], [0, 1, 1])
        self.assertAlmostEqual(scores["accuracy"], 2 / 3)
        self.assertEqual(scores["confusion_matrix"][0][1], 1)
        self.assertEqual(scores["confusion_matrix"][1][0], 0)
        self.assertEqual(tuple(scores["per_class"]), LABELS)
        self.assertAlmostEqual(scores["macro_f1"], 4 / (3 * len(LABELS)))

    def test_adapter_round_trip(self):
        config = DebertaV2Config(
            vocab_size=32, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
            intermediate_size=32, num_labels=len(LABELS),
        )
        base = DebertaV2ForSequenceClassification(config)
        fresh = DebertaV2ForSequenceClassification(config)
        fresh.deberta.load_state_dict(base.deberta.state_dict())
        model = configure_model(base)
        groups = parameter_groups(model)
        self.assertEqual(len(groups["adapter"]), 4)
        tokens = torch.tensor([[1, 2, 3]])
        optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad))
        model(input_ids=tokens, labels=torch.tensor([0])).loss.backward()
        optimizer.step()
        model.eval()
        with TemporaryDirectory() as path:
            model.save_pretrained(path, save_embedding_layers=False)
            restored = PeftModel.from_pretrained(fresh, path, local_files_only=True).eval()
            torch.testing.assert_close(model(input_ids=tokens).logits, restored(input_ids=tokens).logits)
        model.base_model.model.deberta.embeddings.word_embeddings.weight.requires_grad_(True)
        with self.assertRaises(ValueError):
            parameter_groups(model)
