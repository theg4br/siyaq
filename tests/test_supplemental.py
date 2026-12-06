"""Synthetic provenance, split isolation, checksums and fixed domain mixing."""

import json
import sys
import tempfile
import unittest
from collections import Counter
from itertools import islice
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.common import sha256_file
from data.supplemental import load_prepared, load_seeds, prepare_supplement, quarantine_groups, text_key
from training.adaptation import mixed_batches, select_candidate


class SupplementalTests(unittest.TestCase):
    def test_authored_release_counts_and_group_isolation(self):
        rows, hashes = load_seeds(ROOT / "data/supplemental/general_en_ar")
        self.assertEqual(Counter(row["split"] for row in rows), {"train": 228, "validation": 36, "test": 36})
        self.assertEqual(len(hashes), 3)
        groups = {split: {r["group"] for r in rows if r["split"] == split}
                  for split in ("train", "validation", "test")}
        self.assertFalse(groups["train"] & groups["validation"])
        self.assertFalse(groups["train"] & groups["test"])
        self.assertFalse(groups["validation"] & groups["test"])
        self.assertTrue(all("not independently human-reviewed" in r["provenance"] for r in rows))

    def test_overlap_key_ignores_case_punctuation_marks_and_digit_glyphs(self):
        self.assertEqual(text_key(" HELLO, world! "), text_key("hello world"))
        self.assertEqual(text_key("رقم ٢٠٤"), text_key("رَقْم 204"))
        self.assertNotEqual(text_key("أمل"), text_key("امل"))

    def test_invalid_seeds_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "seed_fixture.json"
            base = {"schema_version": 1, "provenance": "Assistant-authored synthetic",
                    "groups": [{"id": "a", "domain": "fixture", "split": "train",
                                "pairs": [["Hello.", "مرحبا."]]}]}
            cases = [
                {**base, "provenance": "Human reviewed"},
                {**base, "groups": base["groups"] * 2},
                {**base, "groups": [{**base["groups"][0], "split": "unknown"}]},
                {**base, "groups": [{**base["groups"][0], "pairs": [["<s>", "مرحبا."]]}]},
                {**base, "groups": [{**base["groups"][0], "pairs": [["Hello\x00", "مرحبا."]]}]},
                {**base, "groups": base["groups"] + [{"id": "b", "domain": "fixture", "split": "test",
                                                       "pairs": [["Hi there.", "مرحبا!"]]}]},
                {**base, "groups": [{**base["groups"][0], "pairs": [["Hello.", "مرحبا."],
                                                                            ["hello!", "أهلا."]]}]},
            ]
            for case in cases:
                path.write_text(json.dumps(case))
                with self.subTest(case=case), self.assertRaises(ValueError):
                    load_seeds(folder)

    def test_quarantine_keeps_whole_family_out(self):
        rows = [{"group": "a", "pair_id": "1"}, {"group": "a", "pair_id": "2"},
                {"group": "b", "pair_id": "3"}]
        kept, rejected = quarantine_groups(rows, {"a"}, "fixture")
        self.assertEqual([row["pair_id"] for row in kept], ["3"])
        self.assertEqual(len(rejected), 2)
        self.assertTrue(all(row["reason"] == "fixture" for row in rejected))

    def test_prepared_checksums_are_enforced(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            hashes = {}
            for name in ("train", "validation", "test", "un_rehearsal"):
                path = folder / f"{name}.parquet"
                pq.write_table(pa.table({"pair_id": ["fixture"]}), path)
                hashes[path.name] = sha256_file(path)
            (folder / "manifest.json").write_text(json.dumps({"files_sha256": hashes}))
            _, pools = load_prepared(folder)
            self.assertEqual(len(pools), 4)
            (folder / "train.parquet").write_bytes(b"corrupt")
            with self.assertRaisesRegex(ValueError, "checksum"):
                load_prepared(folder)

    def test_mix_is_reproducible_balanced_and_train_only(self):
        def row(name):
            return {"pair_id": name, "src_ids": [2, 4, 3], "tgt_ids": [2, 5, 3]}
        general = [row(f"synthetic:{i}") for i in range(3)]
        un = [row(f"un:{i}") for i in range(5)]
        stream = mixed_batches(general, un)
        first = [batch["pair_ids"] for batch in islice(stream, 5)]
        second = [batch["pair_ids"] for batch in islice(mixed_batches(general, un), 5)]
        self.assertEqual(first, second)
        for batch in first:
            self.assertEqual(sum(name.startswith("synthetic:") for name in batch), 4)
            self.assertEqual(sum(name.startswith("un:") for name in batch), 4)
        with self.assertRaises(ValueError):
            next(mixed_batches([], un))

    def test_selection_requires_general_improvement_and_un_retention(self):
        self.assertTrue(select_candidate(4.0, 6.8, baseline_un=6.4, best_general=5.0))
        self.assertFalse(select_candidate(4.0, 7.2, baseline_un=6.4, best_general=5.0))
        self.assertFalse(select_candidate(5.1, 6.0, baseline_un=6.4, best_general=5.0))
        self.assertFalse(select_candidate(float("nan"), 6.0, baseline_un=6.4, best_general=5.0))

    def test_preparer_quarantines_un_holdout_collision_and_whole_consumed_group(self):
        class CharacterProcessor:
            def pad_id(self): return 0
            def unk_id(self): return 1
            def bos_id(self): return 2
            def eos_id(self): return 3

            def encode(self, text, add_bos=False, add_eos=False):
                return ([2] if add_bos else []) + [ord(c) + 4 for c in text] + ([3] if add_eos else [])

            def decode(self, ids):
                return "".join(chr(i - 4) for i in ids)

        processor = CharacterProcessor()

        def encoded(source, target, pair_id):
            return {"pair_id": pair_id, "src_ids": processor.encode(source, True, True),
                    "tgt_ids": processor.encode(target, True, True)}

        un_rows = {"validation": [encoded("Hello.", "أهلا وسهلا.", "un-val")],
                   "test": [encoded("Vote now.", "صوت الآن.", "un-test")],
                   "train": [encoded("Water plants.", "اسق النباتات.", "un-consumed"),
                             encoded("New UN row.", "صف جديد.", "un-rehearsal")]}
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source = root / "seeds"
            source.mkdir()
            groups = [
                {"id": "train", "domain": "fixture", "split": "train",
                 "pairs": [["Hello.", "مرحبا."], ["Welcome.", "أهلا."]]},
                {"id": "bad", "domain": "fixture", "split": "validation",
                 "pairs": [["Water plants.", "اسق النباتات."], ["Dry soil.", "تربة جافة."]]},
                {"id": "good", "domain": "fixture", "split": "validation",
                 "pairs": [["Open library.", "افتح المكتبة."]]},
                {"id": "test", "domain": "fixture", "split": "test",
                 "pairs": [["Clean beach.", "شاطئ نظيف."]]},
            ]
            (source / "seed_fixture.json").write_text(json.dumps(
                {"schema_version": 1, "provenance": "Assistant-authored synthetic", "groups": groups}))
            un = root / "un"
            (un / "tokenizer").mkdir(parents=True)
            tokenizer = un / "tokenizer/shared_bpe.model"
            tokenizer.write_bytes(b"fixture")
            (un / "release_manifest.json").write_text(json.dumps(
                {"status": "ready", "tokenizer_model_sha256": sha256_file(tokenizer)}))
            output = root / "prepared"
            with patch("data.supplemental.spm.SentencePieceProcessor", return_value=processor), patch(
                    "data.supplemental.EncodedTranslationDataset", side_effect=lambda root, split, **kw: un_rows[split]):
                report = prepare_supplement(source, un, output, consumed_prefix=1, rehearsal_pairs=1)
            self.assertEqual(report["counts"], {"train": 1, "validation": 1, "test": 1})
            self.assertEqual(report["quarantined_pairs"], 3)
            self.assertEqual(report["groups"]["validation"], ["good"])
            _, pools = load_prepared(output)
            self.assertEqual(pools["un_rehearsal"][0]["pair_id"], "un-rehearsal")
            with self.assertRaises(FileExistsError):
                prepare_supplement(source, un, output)


if __name__ == "__main__":
    unittest.main()
