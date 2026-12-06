"""Scheduler, RNG and stream-position regression tests for real-data resume."""

import copy
import itertools
import json
import random
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.utils.data import IterableDataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.dataset import collate_translation
from models import Transformer
from training.checkpoints import load_model_checkpoint, save_checkpoint
from training.continuation import (capture_rng, config_signature, make_scheduler,
                                   restore_rng, training_batches, validate_config)
from training.engine import seed_everything, train_batches


class EpochDataset(IterableDataset):
    def set_epoch(self, epoch):
        self.epoch = epoch

    def __iter__(self):
        indices = range(6) if self.epoch % 2 == 0 else reversed(range(6))
        for index in indices:
            yield {"pair_id": str(index), "src_ids": [2, index + 4, 3], "tgt_ids": [2, 10, 3]}


class ContinuationTests(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((ROOT / "configs/training.json").read_text())

    def test_signature_allows_larger_target_but_not_changed_training(self):
        extended = copy.deepcopy(self.config)
        extended.update(max_steps=2000, max_wall_seconds=1200, log_every=100)
        self.assertEqual(config_signature(self.config), config_signature(extended))
        extended["batch_size"] += 1
        self.assertNotEqual(config_signature(self.config), config_signature(extended))

    def test_invalid_bounds_rejected(self):
        validate_config(self.config)
        for key, value in (("max_steps", 0), ("max_wall_seconds", -1), ("batch_size", True),
                           ("label_smoothing", 1.0), ("peak_learning_rate", float("nan"))):
            invalid = dict(self.config, **{key: value})
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_config(invalid)

    def test_warmup_then_decay(self):
        parameter = torch.nn.Parameter(torch.zeros(1))
        optimizer = torch.optim.AdamW([parameter], lr=0.04)
        scheduler = make_scheduler(optimizer, 4)
        rates = []
        for _ in range(8):
            rates.append(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
        self.assertEqual(rates[:4], [0.01, 0.02, 0.03, 0.04])
        self.assertLess(rates[-1], rates[3])

    def test_stream_resume_matches_across_epoch_boundary(self):
        state = {"epoch": 0, "batches_seen": 0}
        stream = training_batches(EpochDataset(), 2, state, 42)
        next(stream)
        next(stream)
        saved = dict(state)
        expected = [next(stream)["pair_ids"] for _ in range(2)]
        restored = training_batches(EpochDataset(), 2, saved, 42)
        actual = [next(restored)["pair_ids"] for _ in range(2)]
        self.assertEqual(actual, expected)
        self.assertEqual(saved, {"epoch": 1, "batches_seen": 1})

    def test_rng_restore(self):
        seed_everything(12)
        state = capture_rng()
        expected = random.random(), torch.rand(4)
        random.random()
        torch.rand(10)
        restore_rng(state)
        self.assertEqual(random.random(), expected[0])
        torch.testing.assert_close(torch.rand(4), expected[1])

    def test_checkpoint_continuation_matches_uninterrupted_cpu_updates(self):
        seed_everything(123)
        config = dict(src_vocab_size=24, trg_vocab_size=24, embed_size=16,
                      num_layers=1, heads=4, dropout=0.1, max_length=12)
        model = Transformer(**config)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.02)
        scheduler = make_scheduler(optimizer, 4)
        scaler = torch.amp.GradScaler("cuda", enabled=False)
        batch = collate_translation([{"pair_id": "fixture", "src_ids": [2, 4, 5, 3], "tgt_ids": [2, 6, 3]}])
        options = dict(label_smoothing=0.1, use_amp=False, scaler=scaler, scheduler=scheduler)
        train_batches(model, itertools.repeat(batch), optimizer, torch.device("cpu"), max_steps=4, **options)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "resume.pt"
            save_checkpoint(path, model, config, optimizer, scheduler_state_dict=scheduler.state_dict(),
                            scaler_state_dict=scaler.state_dict(), rng_state=capture_rng())
            train_batches(model, itertools.repeat(batch), optimizer, torch.device("cpu"),
                          max_steps=3, start_step=4, **options)
            restored, checkpoint = load_model_checkpoint(path)
            restored_optimizer = torch.optim.AdamW(restored.parameters(), lr=0.02)
            restored_scheduler = make_scheduler(restored_optimizer, 4)
            restored_optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            restored_scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            restored_scaler = torch.amp.GradScaler("cuda", enabled=False)
            restored_scaler.load_state_dict(checkpoint["scaler_state_dict"])
            restore_rng(checkpoint["rng_state"])
            train_batches(restored, itertools.repeat(batch), restored_optimizer, torch.device("cpu"),
                          max_steps=3, start_step=4, use_amp=False, scaler=restored_scaler,
                          scheduler=restored_scheduler)
            for name, value in model.state_dict().items():
                torch.testing.assert_close(value, restored.state_dict()[name], rtol=0, atol=0)

    def test_callback_stops_at_completed_step(self):
        model = Transformer(24, 24, embed_size=16, num_layers=1, heads=4, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
        batch = collate_translation([{"pair_id": "fixture", "src_ids": [2, 4, 3], "tgt_ids": [2, 5, 3]}])
        records = train_batches(model, itertools.repeat(batch), optimizer, torch.device("cpu"),
                                max_steps=10, start_step=5,
                                on_step=lambda record: record["step"] < 7)
        self.assertEqual([record["step"] for record in records], [6, 7])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA AMP regression requires a GPU")
    def test_amp_overflow_retries_batch_without_extra_update(self):
        model = Transformer(24, 24, embed_size=16, num_layers=1, heads=4, dropout=0.0).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scheduler = make_scheduler(optimizer, 4)
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        parameter = next(model.parameters())
        calls = []

        def overflow_once(gradient):
            calls.append(1)
            return torch.full_like(gradient, float("inf")) if len(calls) == 1 else gradient

        handle = parameter.register_hook(overflow_once)
        batch = collate_translation([{"pair_id": "fixture", "src_ids": [2, 4, 3], "tgt_ids": [2, 5, 3]}])
        try:
            records = train_batches(model, [batch], optimizer, torch.device("cuda"), max_steps=1,
                                    scaler=scaler, scheduler=scheduler)
        finally:
            handle.remove()
        self.assertEqual(len(calls), 2)
        self.assertEqual(records[0]["amp_retries"], 1)
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertEqual(scaler.get_scale(), 64)
        self.assertEqual(int(optimizer.state[parameter]["step"]), 1)
        self.assertTrue(all(torch.isfinite(value).all() for value in model.parameters()))

    def test_non_amp_nonfinite_gradient_fails_without_weight_update(self):
        model = Transformer(24, 24, embed_size=16, num_layers=1, heads=4, dropout=0.0)
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        parameter = next(model.parameters())
        before = parameter.detach().clone()
        handle = parameter.register_hook(lambda gradient: torch.full_like(gradient, float("inf")))
        batch = collate_translation([{"pair_id": "fixture", "src_ids": [2, 4, 3], "tgt_ids": [2, 5, 3]}])
        try:
            with self.assertRaises(RuntimeError):
                train_batches(model, [batch], optimizer, torch.device("cpu"), max_steps=1, use_amp=False)
        finally:
            handle.remove()
        torch.testing.assert_close(parameter, before, rtol=0, atol=0)
        self.assertFalse(optimizer.state)


if __name__ == "__main__":
    unittest.main()
