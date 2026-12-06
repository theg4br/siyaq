"""Bounded optimization and checkpoint regression tests using tiny CPU fixtures."""

import itertools
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from data.dataset import collate_translation
from models import Transformer
from training.checkpoints import load_model_checkpoint, save_checkpoint
from training.engine import evaluate_batches, loss_and_accuracy, train_batches
from training.smoke import select_small_batch
from unittest.mock import patch


class TrainingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.config = dict(src_vocab_size=24, trg_vocab_size=24, embed_size=16,
                           num_layers=1, heads=4, dropout=0.0, max_length=12)
        self.model = Transformer(**self.config)
        self.batch = collate_translation([
            {"pair_id": "one", "src_ids": [2, 4, 3], "tgt_ids": [2, 6, 3]},
            {"pair_id": "two", "src_ids": [2, 5, 7, 3], "tgt_ids": [2, 8, 9, 3]},
        ])
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=0.03, weight_decay=0.0)
        self.device = torch.device("cpu")

    def test_exact_step_bound_and_loss_reduction(self):
        before = evaluate_batches(self.model, [self.batch], self.device)["loss"]
        history = train_batches(self.model, itertools.repeat(self.batch), self.optimizer, self.device,
                                max_steps=10, label_smoothing=0.0)
        after = evaluate_batches(self.model, [self.batch], self.device)["loss"]
        self.assertEqual(len(history), 10)
        self.assertLess(after, before)

    def test_loss_ignores_padding(self):
        labels = self.batch["tgt_output"]
        logits = self.model(self.batch["src_input"], self.batch["tgt_input"])
        loss, tokens, _ = loss_and_accuracy(logits, labels)
        altered = logits.detach().clone()
        altered[labels.eq(0)] = 10000
        actual, count, _ = loss_and_accuracy(altered, labels)
        torch.testing.assert_close(loss.detach(), actual)
        self.assertEqual(tokens, count)

    def test_evaluation_batch_cap(self):
        result = evaluate_batches(self.model, itertools.repeat(self.batch), self.device, max_batches=2)
        self.assertEqual(result["batches"], 2)

    def test_empty_and_invalid_training_rejected(self):
        with self.assertRaises(ValueError):
            train_batches(self.model, [], self.optimizer, self.device, max_steps=1)
        with self.assertRaises(ValueError):
            train_batches(self.model, [self.batch], self.optimizer, self.device, max_steps=0)
        with self.assertRaises(ValueError):
            loss_and_accuracy(torch.zeros(1, 2, 24), torch.zeros(1, 2, dtype=torch.long))

    def test_checkpoint_roundtrip_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            save_checkpoint(path, self.model, self.config, self.optimizer, completed_steps=0)
            restored, metadata = load_model_checkpoint(path)
            self.assertEqual(metadata["completed_steps"], 0)
            for key, value in self.model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[key])
            with self.assertRaises(FileExistsError):
                save_checkpoint(path, self.model, self.config, self.optimizer)

    def test_legacy_checkpoint_is_not_silently_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "legacy.pt"
            torch.save({"epoch": 42}, path)
            with self.assertRaises(ValueError):
                load_model_checkpoint(path)

    def test_short_pair_selection_is_bounded_and_never_truncates(self):
        rows = [{"pair_id": str(i), "src_ids": [2] + [4]*i + [3], "tgt_ids": [2, 5, 3]}
                for i in (8, 3, 2)]
        with patch("training.smoke.EncodedTranslationDataset", return_value=rows):
            batch = select_small_batch("unused", "train", batch_size=2, max_tokens=5, max_scan=3)
            self.assertEqual(batch["pair_ids"], ["3", "2"])
            with self.assertRaises(ValueError):
                select_small_batch("unused", "train", batch_size=2, max_tokens=5, max_scan=2)


if __name__ == "__main__":
    unittest.main()
