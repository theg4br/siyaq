"""End-to-end data-only release and teacher-forcing regression tests."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import sentencepiece as spm
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.common import load_config
from data.dataset import EncodedTranslationDataset, collate_translation
from data.pipeline import deduplicate_and_split, stream_clean
from data.tokenization import encode_split, train_tokenizer
from data.validation import validate_release


class ModelInputTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        cls.config = copy.deepcopy(load_config())
        cls.config.update(output_dir=str(cls.root), expected_rows=800, expected_shards=1,
                          validation_basis_points=1000, test_basis_points=1000,
                          stream_workers=1, tokenizer_vocab_size=512, tokenizer_train_pairs=100,
                          max_sequence_length=64, encoded_shard_rows=100)
        pairs = [{"source": f"The committee approved resolution number {i} today.",
                  "target": f"اعتمدت اللجنة القرار رقم {i} اليوم."} for i in range(800)]

        def batches(file, config):
            for offset in range(0, len(pairs), 100):
                yield offset, pa.Table.from_pylist(pairs[offset:offset+100]).to_batches()[0]

        inventory = {"files": [{"path": "ar-en/fixture.parquet"}], "expected_rows": len(pairs)}
        with patch("data.pipeline.stream_shard", batches):
            stream_clean(cls.config, inventory)
        cls.clean = deduplicate_and_split(cls.config)
        cls.tokenizer = train_tokenizer(cls.config)
        for split in ("train", "validation", "test"):
            encode_split(cls.config, split)
        cls.validation = validate_release(cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_full_release_and_train_only_vocabulary(self):
        self.assertEqual(self.validation["status"], "PASS")
        self.assertTrue(all(self.validation["checks"].values()))
        self.assertIn("duckdb", self.validation["software_versions"])
        self.assertEqual(self.tokenizer["training_pairs"], 100)
        self.assertEqual(self.tokenizer["training_split"], "train")
        self.assertEqual(train_tokenizer(self.config), self.tokenizer)
        processor = spm.SentencePieceProcessor(model_file=str(self.root / "tokenizer/shared_bpe.model"))
        text = "Unseen 🧪 ورموز عربية جديدة"
        tokens = processor.encode(text)
        self.assertNotIn(self.config["unk_id"], tokens)
        self.assertEqual(processor.decode(tokens), text)

    def test_shift_padding_and_boolean_mask_polarity(self):
        examples = [{"pair_id": "a", "src_ids": [2, 10, 11, 3], "tgt_ids": [2, 20, 21, 3]},
                    {"pair_id": "b", "src_ids": [2, 12, 3], "tgt_ids": [2, 22, 3]}]
        batch = collate_translation(examples)
        self.assertEqual(batch["tgt_input"].tolist(), [[2, 20, 21], [2, 22, 0]])
        self.assertEqual(batch["tgt_output"].tolist(), [[20, 21, 3], [22, 3, 0]])
        self.assertEqual(batch["src_key_padding_mask"].tolist(), [[False]*4, [False, False, False, True]])
        self.assertEqual(batch["tgt_causal_mask"].tolist(), [[False, True, True], [False, False, True], [False, False, False]])
        self.assertEqual(batch["ntokens"], 5)
        self.assertEqual(batch["src_input"].dtype, torch.long)
        with self.assertRaises(ValueError):
            collate_translation([])

    def test_loader_reads_every_pair_once_and_workers_do_not_duplicate(self):
        dataset = EncodedTranslationDataset(self.root, "train", shuffle=False)
        direct = [row["pair_id"] for row in dataset]
        self.assertEqual(len(direct), len(dataset))
        self.assertEqual(len(set(direct)), len(direct))
        loaded = []
        for batch in DataLoader(dataset, batch_size=16, collate_fn=collate_translation, num_workers=2,
                                multiprocessing_context="spawn"):
            loaded.extend(batch["pair_ids"])
            self.assertLessEqual(batch["src_input"].size(1), self.config["max_sequence_length"])
        self.assertEqual(set(direct), set(loaded))
        self.assertEqual(len(direct), len(loaded))

    def test_bounded_shuffle_is_reproducible_and_changes_by_epoch(self):
        dataset = EncodedTranslationDataset(self.root, "train", seed=7, shuffle_buffer=12)
        first = [row["pair_id"] for row in dataset]
        self.assertEqual(first, [row["pair_id"] for row in dataset])
        dataset.set_epoch(1)
        second = [row["pair_id"] for row in dataset]
        self.assertNotEqual(first, second)
        self.assertEqual(set(first), set(second))

    def test_shuffled_workers_partition_the_same_file_order(self):
        dataset = EncodedTranslationDataset(self.root, "train", shuffle=True, seed=19, shuffle_buffer=64)
        loaded = []
        for batch in DataLoader(dataset, batch_size=16, collate_fn=collate_translation,
                                num_workers=2, multiprocessing_context="spawn"):
            loaded.extend(batch["pair_ids"])
        self.assertEqual(len(loaded), len(dataset))
        self.assertEqual(len(set(loaded)), len(loaded))
        self.assertEqual(set(loaded), {row["pair_id"] for row in dataset})

    def test_unvalidated_release_is_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(ValueError):
                EncodedTranslationDataset(folder)

    def test_validation_failure_revokes_readiness_and_corruption_is_detected(self):
        shard = next((self.root / "encoded/train").glob("*.parquet"))
        original = shard.read_bytes()
        try:
            shard.write_bytes(original + b"corrupt")
            dataset = EncodedTranslationDataset(self.root, "train", shuffle=False)
            with self.assertRaises(ValueError):
                list(dataset)
            with self.assertRaises(ValueError):
                validate_release(self.config)
            self.assertEqual(json.loads((self.root / "release_manifest.json").read_text())["status"], "failed")
            with self.assertRaises(ValueError):
                EncodedTranslationDataset(self.root)
        finally:
            shard.write_bytes(original)
            validate_release(self.config)

    def test_tokenizer_training_text_is_hash_checked(self):
        sample = self.root / "tokenizer/training_sample.txt"
        original = sample.read_bytes()
        try:
            sample.write_bytes(original + b"unexpected text\n")
            with self.assertRaisesRegex(ValueError, "training_sample_text_hash"):
                validate_release(self.config)
            self.assertEqual(json.loads((self.root / "release_manifest.json").read_text())["status"], "failed")
        finally:
            sample.write_bytes(original)
            validate_release(self.config)


if __name__ == "__main__":
    unittest.main()
