"""Exhaustive release checks; publish readiness only after every check passes."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import sentencepiece as spm

from .cleaning import connection
from .common import fingerprint, output_root, sha256_file, sql_string, write_json
from .tokenization import ENCODED_SCHEMA


def _validate_release(config: dict[str, Any]) -> dict[str, Any]:
    root = output_root(config)
    cleaning = json.loads((root / "cleaning_report.json").read_text())
    clean = json.loads((root / "clean_manifest.json").read_text())
    tokenizer = json.loads((root / "tokenizer/manifest.json").read_text())
    checks = {}

    def check(name, condition):
        checks[name] = bool(condition)
        if not condition:
            raise ValueError(f"Release check failed: {name}")

    check("current_cleaning_fingerprint", cleaning["fingerprint"] == fingerprint(config) == clean["fingerprint"])
    check("complete_input_census", cleaning["statistics"]["raw_rows"] == config["expected_rows"])
    check("no_raw_files_saved", cleaning["raw_files_saved"] == 0)
    check("filter_row_conservation", sum(cleaning["counts"].values()) == config["expected_rows"])
    check("exclusive_rejection_accounting", sum(cleaning["statistics"]["primary_reasons"].values()) == cleaning["counts"]["quarantine"])
    check("split_row_conservation", sum(clean["split_counts"].values()) == clean["deduplication_counts"]["unique_targets"])
    for file in clean["files"]:
        path = root / file["path"]
        check(f"clean_hash:{file['path']}", sha256_file(path) == file["sha256"])
        check(f"clean_rows:{file['path']}", pq.read_metadata(path).num_rows == file["rows"])
    for split in ("train", "validation", "test"):
        check(f"clean_manifest_count:{split}",
              sum(file["rows"] for file in clean["files"] if file["split"] == split)
              == clean["split_counts"][split])
    check("tokenizer_uses_this_release", tokenizer["clean_manifest_sha256"] == sha256_file(root / "clean_manifest.json"))
    check("tokenizer_model_hash", tokenizer["model_sha256"] == sha256_file(root / "tokenizer/shared_bpe.model"))
    check("training_sample_ids_hash", tokenizer["training_pair_ids_sha256"] == sha256_file(root / "tokenizer/training_pair_ids.parquet"))
    check("training_sample_text_hash", tokenizer["training_sample_sha256"] == sha256_file(root / "tokenizer/training_sample.txt"))
    processor = spm.SentencePieceProcessor(model_file=str(root / "tokenizer/shared_bpe.model"))
    check("vocabulary_size", processor.vocab_size() == config["tokenizer_vocab_size"])
    for name in ("pad", "unk", "bos", "eos"):
        check(f"special_id:{name}", getattr(processor, f"{name}_id")() == config[f"{name}_id"])

    con = connection(config)
    con.execute(f"SET temp_directory={sql_string(root / 'work/validation-spill')}")
    encoded_manifests = {}
    try:
        con.execute(f"CREATE VIEW clean AS SELECT * FROM read_parquet({sql_string(root / 'clean/*/*.parquet')})")
        for key in ("pair_id", "source_key", "target_key"):
            duplicates = con.execute(f"SELECT {key} FROM clean GROUP BY {key} HAVING count(*)>1 LIMIT 1").fetchall()
            check(f"globally_unique:{key}", not duplicates)
        leaked = con.execute(f"""SELECT count(*) FROM read_parquet({sql_string(root / 'tokenizer/training_pair_ids.parquet')}) sample
            ANTI JOIN (SELECT pair_id FROM clean WHERE split='train') training USING(pair_id)""").fetchall()[0][0]
        check("bpe_training_has_no_holdout_pairs", leaked == 0)
        for split in ("train", "validation", "test"):
            manifest_path = root / "encoded" / f"{split}_manifest.json"
            manifest = json.loads(manifest_path.read_text())
            encoded_manifests[split] = manifest
            check(f"encoding_identity:{split}", manifest["identity"] == {
                "tokenizer_sha256": tokenizer["model_sha256"],
                "clean_manifest_sha256": sha256_file(root / "clean_manifest.json"),
                "max_sequence_length": config["max_sequence_length"],
            })
            stats = manifest["statistics"]
            check(f"encoded_input_rows:{split}", stats["input_pairs"] == clean["split_counts"][split])
            rejected = sum(stats.get(reason, 0) for reason in ("token_length", "unknown_token", "roundtrip_mismatch"))
            check(f"encoding_row_conservation:{split}", stats["input_pairs"] == stats["accepted_pairs"] + rejected)
            for item in manifest["files"]:
                path = root / "encoded" / split / item["name"]
                check(f"encoded_hash:{split}/{item['name']}", sha256_file(path) == item["sha256"])
                check(f"encoded_schema:{split}/{item['name']}", pq.read_schema(path) == ENCODED_SCHEMA)
                check(f"encoded_rows:{split}/{item['name']}", pq.read_metadata(path).num_rows == item["rows"])
            check(f"encoded_manifest_count:{split}", sum(item["rows"] for item in manifest["files"]) == stats["accepted_pairs"])
            for item in manifest["quarantine_files"]:
                path = root / "encoding_quarantine" / split / item["name"]
                check(f"encoding_quarantine_hash:{split}/{item['name']}", sha256_file(path) == item["sha256"])
            check(f"encoding_quarantine_count:{split}", sum(item["rows"] for item in manifest["quarantine_files"]) == rejected)
            con.execute(f"CREATE OR REPLACE VIEW encoded AS SELECT * FROM read_parquet({sql_string(root / 'encoded' / split / '*.parquet')})")
            predicates = []
            for side in ("src", "tgt"):
                column = f"{side}_ids"
                predicates += [f"{column} IS NULL", f"len({column}) != {side}_length", f"len({column}) < 3",
                               f"len({column}) > {config['max_sequence_length']}",
                               f"{column}[1] != {config['bos_id']}", f"{column}[-1] != {config['eos_id']}",
                               f"list_min({column}) < 0", f"list_max({column}) >= {processor.vocab_size()}",
                               f"list_contains({column},{config['pad_id']})", f"list_contains({column},{config['unk_id']})",
                               f"len(list_filter({column}, lambda token: token={config['bos_id']})) != 1",
                               f"len(list_filter({column}, lambda token: token={config['eos_id']})) != 1",
                               f"len(list_filter({column}, lambda token: token IS NULL)) != 0"]
            bad = con.execute("SELECT count(*) FROM encoded WHERE " + " OR ".join(predicates)).fetchall()[0][0]
            check(f"all_token_sequences_valid:{split}", bad == 0)
            duplicate_ids = con.execute("SELECT pair_id FROM encoded GROUP BY pair_id HAVING count(*)>1 LIMIT 1").fetchall()
            check(f"no_encoded_duplicates:{split}", not duplicate_ids)
            outside = con.execute(f"SELECT count(*) FROM encoded e ANTI JOIN (SELECT pair_id FROM clean WHERE split='{split}') c USING(pair_id)").fetchall()[0][0]
            check(f"encoded_membership:{split}", outside == 0)
            print(f"Validated {split}: {stats['accepted_pairs']:,} model-ready pairs", flush=True)
    finally:
        con.close()
    report = {"status": "PASS", "checked_at_utc": datetime.now(timezone.utc).isoformat(), "checks": checks,
              "python_version": sys.version.split()[0],
              "software_versions": {name: version(name) for name in
                                    ("torch", "pyarrow", "duckdb", "fsspec", "aiohttp", "sentencepiece")},
              "scope": "full local clean and encoded release, all rows and all artifact hashes",
              "semantic_equivalence_certified": False,
              "limitations": ["Formal UN domain", "Rule-based filters cannot prove semantic alignment",
                              "No document IDs: holdouts guarantee normalized source/target separation, not document separation"]}
    write_json(root / "validation_report.json", report)
    release = {"status": "ready", "dataset": config["dataset"], "revision": config["revision"],
               "direction": "en->ar", "cleaning_fingerprint": cleaning["fingerprint"],
               "config": config, "clean_split_counts": clean["split_counts"],
               "encoded_split_counts": {split: m["statistics"]["accepted_pairs"] for split, m in encoded_manifests.items()},
               "vocab_size": processor.vocab_size(), "special_ids": tokenizer["special_ids"],
               "validation_report_sha256": sha256_file(root / "validation_report.json"),
               "tokenizer_model_sha256": tokenizer["model_sha256"],
               "encoded_manifests_sha256": {split: sha256_file(root / 'encoded' / f'{split}_manifest.json') for split in encoded_manifests}}
    write_json(root / "release_manifest.json", release)
    return report


def validate_release(config: dict[str, Any]) -> dict[str, Any]:
    """A failed revalidation must never leave an older ready marker usable."""
    path = output_root(config) / "release_manifest.json"
    write_json(path, {"status": "validating"})
    try:
        return _validate_release(config)
    except Exception as error:
        write_json(path, {"status": "failed", "error": str(error)})
        raise
