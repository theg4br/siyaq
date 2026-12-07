"""Token weighting, accumulated resume and bounded evaluation regressions."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from data.common import sha256_file, write_json
from data.dataset import collate_translation
from evaluation.reporting import evaluate_checkpoint
from models import Transformer
from training.continuation import config_signature, make_scheduler, run_training
from training.engine import train_batches


class EfficientTrainingTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        self.model_config = dict(src_vocab_size=24, trg_vocab_size=24, embed_size=8,
                                 num_layers=1, heads=2, forward_expansion=2, dropout=0.0,
                                 max_length=12, src_pad_idx=0, trg_pad_idx=0)
        self.rows = [
            {"pair_id": "a", "src_ids": [2, 4, 3], "tgt_ids": [2, 7, 3]},
            {"pair_id": "b", "src_ids": [2, 5, 6, 3], "tgt_ids": [2, 8, 9, 10, 3]},
            {"pair_id": "c", "src_ids": [2, 11, 3], "tgt_ids": [2, 12, 3]},
        ]

    def test_unequal_token_microbatches_match_one_large_update(self):
        model = Transformer(**self.model_config)
        accumulated = copy.deepcopy(model)
        full_optimizer = torch.optim.SGD(model.parameters(), lr=0.02)
        micro_optimizer = torch.optim.SGD(accumulated.parameters(), lr=0.02)
        options = dict(max_steps=1, label_smoothing=0.1, max_grad_norm=100, use_amp=False)
        full = train_batches(model, [collate_translation(self.rows)], full_optimizer, torch.device("cpu"), **options)
        micro = train_batches(accumulated, [collate_translation([row]) for row in self.rows],
                              micro_optimizer, torch.device("cpu"), accumulation_steps=3, **options)
        for name, tensor in model.state_dict().items():
            torch.testing.assert_close(tensor, accumulated.state_dict()[name], atol=1e-7, rtol=1e-6)
        self.assertAlmostEqual(full[0]["loss"], micro[0]["loss"], places=6)
        self.assertEqual(micro[0]["tokens"], 8)
        self.assertEqual(micro[0]["examples"], 3)

    def test_partial_window_flush_and_no_extra_consumption(self):
        model = Transformer(**self.model_config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        stream = iter([collate_translation([row]) for row in self.rows])
        first = train_batches(model, stream, optimizer, torch.device("cpu"), max_steps=1,
                              accumulation_steps=2, use_amp=False)
        self.assertEqual(first[0]["examples"], 2)
        second = train_batches(model, stream, optimizer, torch.device("cpu"), max_steps=2,
                               accumulation_steps=2, use_amp=False)
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0]["examples"], 1)
        self.assertEqual(second[0]["microbatches"], 1)

    def test_accumulation_is_critical_but_one_preserves_legacy_signature(self):
        config = json.loads((ROOT / "configs/training.json").read_text())
        self.assertEqual(config_signature(config), config_signature(dict(config, accumulation_steps=1)))
        self.assertNotEqual(config_signature(config), config_signature(dict(config, accumulation_steps=2)))

    def test_accumulation_rejects_invalid_bounds_and_empty_labels(self):
        model = Transformer(**self.model_config)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        batch = collate_translation([self.rows[0]])
        for value in (0, -1, True, 1.5):
            with self.subTest(value=value), self.assertRaises(ValueError):
                train_batches(model, [batch], optimizer, torch.device("cpu"), max_steps=1,
                              accumulation_steps=value)
        bad = dict(batch, tgt_output=torch.zeros_like(batch["tgt_output"]))
        with self.assertRaises(ValueError):
            train_batches(model, [batch, bad], optimizer, torch.device("cpu"), max_steps=1,
                          accumulation_steps=2)
        self.assertFalse(optimizer.state)

    def make_release(self, root):
        """Minimal structurally valid reader fixture, not a real corpus certification."""
        (root / "tokenizer").mkdir(parents=True)
        tokenizer = root / "tokenizer/shared_bpe.model"
        tokenizer.write_bytes(b"test-only tokenizer; decoder is mocked in evaluation")
        manifests = {}
        for split in ("train", "validation", "test"):
            folder = root / "encoded" / split
            folder.mkdir(parents=True)
            part = folder / "part-00000.parquet"
            pq.write_table(pa.Table.from_pylist(self.rows), part)
            manifest = folder.parent / f"{split}_manifest.json"
            write_json(manifest, {"statistics": {"accepted_pairs": len(self.rows)},
                                 "files": [{"name": part.name, "sha256": sha256_file(part)}]})
            manifests[split] = sha256_file(manifest)
        write_json(root / "release_manifest.json", {"status": "ready", "vocab_size": 24,
                   "special_ids": {"pad": 0}, "tokenizer_model_sha256": sha256_file(tokenizer),
                   "encoded_manifests_sha256": manifests})

    def run_config(self):
        config = json.loads((ROOT / "configs/training.json").read_text())
        config.update(model=dict(self.model_config, dropout=0.1), max_steps=3, batch_size=1,
                      accumulation_steps=2, validation_batches=1, validate_every=1,
                      max_wall_seconds=120, use_amp=False)
        return config

    def test_training_origin_is_explicit_and_exclusive(self):
        with tempfile.TemporaryDirectory() as temp:
            for options in ({}, {"fresh": True, "resume": "missing.pt"},
                            {"fresh": True, "init_checkpoint": "missing.pt"},
                            {"resume": "missing.pt", "init_checkpoint": "other.pt"}):
                with self.subTest(options=options), self.assertRaisesRegex(ValueError, "exactly one"):
                    run_training(self.run_config(), Path(temp) / "run", **options)
            self.assertFalse((Path(temp) / "run").exists())

    def test_fresh_accumulated_resume_matches_uninterrupted_across_epochs(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_release(root / "data")
            config = self.run_config()
            full = run_training(config, root / "full", fresh=True, data_dir=root / "data", device="cpu")
            first = run_training(dict(config, max_steps=1), root / "first", fresh=True,
                                 data_dir=root / "data", device="cpu")
            resumed = run_training(config, root / "resumed", resume=first["last_checkpoint"],
                                   data_dir=root / "data", device="cpu")
            a = torch.load(full["last_checkpoint"], weights_only=True)
            b = torch.load(resumed["last_checkpoint"], weights_only=True)
            for name, tensor in a["model_state_dict"].items():
                torch.testing.assert_close(tensor, b["model_state_dict"][name], atol=0, rtol=0)
            self.assertEqual(a["history"], b["history"])
            self.assertEqual(b["training_state_version"], 2)
            self.assertEqual(full["training_examples_seen"], 6)
            self.assertEqual(full["state"]["epoch"], 1)
            self.assertEqual(full["state"]["batches_seen"], 3)
            with self.assertRaisesRegex(ValueError, "configuration differs"):
                run_training(dict(config, accumulation_steps=1), root / "wrong",
                             resume=first["last_checkpoint"], data_dir=root / "data", device="cpu")
            for field, message in (("training_engine_sha256", "Training engine changed"),
                                   ("training_runner_sha256", "Training runner changed")):
                changed = torch.load(first["last_checkpoint"], weights_only=True)
                changed[field] = "changed"
                path = root / f"{field}.pt"
                torch.save(changed, path)
                with self.assertRaisesRegex(ValueError, message):
                    run_training(config, root / field, resume=path, data_dir=root / "data", device="cpu")
            # A synthetic legacy checkpoint exercises the unchanged one-batch path.
            single = run_training(dict(config, accumulation_steps=1, max_steps=1), root / "single",
                                  fresh=True, data_dir=root / "data", device="cpu")
            legacy = torch.load(single["last_checkpoint"], weights_only=True)
            legacy["training_state_version"] = 1
            legacy.pop("training_engine_sha256")
            legacy.pop("training_runner_sha256")
            legacy_path = root / "legacy.pt"
            torch.save(legacy, legacy_path)
            continued = run_training(dict(config, accumulation_steps=1, max_steps=2), root / "legacy_resume",
                                     resume=legacy_path, data_dir=root / "data", device="cpu")
            self.assertEqual(continued["new_updates"], 1)

    def test_evaluation_caps_examples_checks_identity_and_never_mutates_checkpoint(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            self.make_release(root / "data")
            trained = run_training(dict(self.run_config(), max_steps=1), root / "run",
                                   fresh=True, data_dir=root / "data", device="cpu")
            path = Path(trained["last_checkpoint"])
            before = sha256_file(path)
            with patch("evaluation.reporting.spm.SentencePieceProcessor") as processor:
                processor.return_value.decode.side_effect = lambda ids: " ".join(map(str, ids))
                report = evaluate_checkpoint(path, root / "data", batch_size=2, max_batches=1,
                                             generate_examples=1, max_new_tokens=3)
                self.assertEqual(report["evaluated_pairs"], 2)
                self.assertFalse(report["full_split"])
                self.assertEqual(len(report["generation"]["examples"]), 1)
                full = evaluate_checkpoint(path, root / "data", batch_size=2, max_batches=None,
                                           generate_examples=0, max_new_tokens=3)
                self.assertTrue(full["full_split"])
                self.assertEqual(full["metrics"]["tokens"], 8)
            self.assertEqual(before, sha256_file(path))
            (root / "data/tokenizer/shared_bpe.model").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "identities"):
                evaluate_checkpoint(path, root / "data", generate_examples=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_amp_overflow_retries_whole_window_once(self):
        model = Transformer(**self.model_config).cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
        scheduler = make_scheduler(optimizer, 4)
        scaler = torch.amp.GradScaler("cuda", init_scale=128)
        parameter = next(model.parameters())
        calls = []

        def overflow_second(gradient):
            calls.append(1)
            return torch.full_like(gradient, float("inf")) if len(calls) == 2 else gradient

        handle = parameter.register_hook(overflow_second)
        try:
            result = train_batches(model, [collate_translation([row]) for row in self.rows[:2]],
                                   optimizer, torch.device("cuda"), max_steps=1, accumulation_steps=2,
                                   scaler=scaler, scheduler=scheduler)
        finally:
            handle.remove()
        self.assertEqual(len(calls), 4)
        self.assertEqual(result[0]["amp_retries"], 1)
        self.assertEqual(result[0]["tokens"], 6)
        self.assertEqual(result[0]["examples"], 2)
        self.assertEqual(int(optimizer.state[parameter]["step"]), 1)
        self.assertEqual(scheduler.last_epoch, 1)
        self.assertEqual(scaler.get_scale(), 64)


if __name__ == "__main__":
    unittest.main()
