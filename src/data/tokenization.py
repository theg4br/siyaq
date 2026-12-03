"""Train-only shared BPE and bounded, lossless token encoding."""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm

from .cleaning import connection
from .common import output_root, sha256_file, sql_string, write_json


def train_tokenizer(config: dict[str, Any]) -> dict[str, Any]:
    root = output_root(config)
    clean = json.loads((root / "clean_manifest.json").read_text())
    folder = root / "tokenizer"
    folder.mkdir(exist_ok=True)
    receipt = folder / "manifest.json"
    if receipt.exists():
        manifest = json.loads(receipt.read_text())
        if manifest["clean_manifest_sha256"] != sha256_file(root / "clean_manifest.json"):
            raise ValueError("Tokenizer was trained on a different clean release.")
        if sha256_file(folder / "shared_bpe.model") != manifest["model_sha256"]:
            raise ValueError("Tokenizer model hash mismatch.")
        return manifest
    sample = folder / "training_sample.txt"
    con = connection(config)
    sampled_ids = []
    try:
        con.execute(f"SET temp_directory={sql_string(root / 'work/tokenizer-spill')}")
        con.execute(f"""SELECT pair_id, source, target FROM read_parquet({sql_string(root / 'clean/train/*.parquet')})
            ORDER BY sha256('{config['seed']}:bpe:' || pair_id)
            LIMIT {int(config['tokenizer_train_pairs'])}""")
        with sample.open("w", encoding="utf-8") as stream:
            while rows := con.fetchmany(4096):
                for pair_id, source, target in rows:
                    sampled_ids.append(pair_id)
                    stream.write(source + "\n" + target + "\n")
    finally:
        con.close()
    if not sampled_ids:
        raise ValueError("No training pairs for tokenizer.")
    pq.write_table(pa.table({"pair_id": sampled_ids}), folder / "training_pair_ids.parquet", compression="zstd")
    print(f"Training shared BPE on {len(sampled_ids):,} train-only pairs", flush=True)
    spm.SentencePieceTrainer.train(
        input=str(sample), model_prefix=str(folder / "shared_bpe"), model_type="bpe",
        vocab_size=config["tokenizer_vocab_size"], character_coverage=1.0,
        byte_fallback=True, normalization_rule_name="identity", remove_extra_whitespaces=False,
        input_sentence_size=0, shuffle_input_sentence=False, num_threads=config["duckdb_threads"],
        max_sentence_length=config["max_characters"] * 4 + 16,
        pad_id=config["pad_id"], unk_id=config["unk_id"], bos_id=config["bos_id"], eos_id=config["eos_id"],
        hard_vocab_limit=True, minloglevel=1,
    )
    processor = spm.SentencePieceProcessor(model_file=str(folder / "shared_bpe.model"))
    manifest = {"clean_manifest_sha256": sha256_file(root / "clean_manifest.json"),
                "training_split": "train", "training_pairs": len(sampled_ids),
                "training_pair_ids_sha256": sha256_file(folder / "training_pair_ids.parquet"),
                "training_sample_sha256": sha256_file(sample),
                "model_sha256": sha256_file(folder / "shared_bpe.model"),
                "vocab_size": processor.vocab_size(), "algorithm": "shared BPE with UTF-8 byte fallback",
                "normalization": "identity: cleaning is explicit upstream",
                "special_ids": {name: config[f"{name}_id"] for name in ("pad", "unk", "bos", "eos")},
                "training_rule": "deterministic SHA256 sample from train only; validation/test never used"}
    write_json(receipt, manifest)
    return manifest


ENCODED_SCHEMA = pa.schema([
    ("pair_id", pa.string()), ("src_ids", pa.list_(pa.int32())),
    ("tgt_ids", pa.list_(pa.int32())), ("src_length", pa.int32()), ("tgt_length", pa.int32()),
])
REJECTION_SCHEMA = pa.schema([
    ("pair_id", pa.string()), ("src_length", pa.int32()), ("tgt_length", pa.int32()), ("reason", pa.string()),
])


class ShardWriter:
    """Write bounded Parquet parts without collecting a whole split in RAM."""
    def __init__(self, folder: Path, schema: pa.Schema, max_rows: int):
        self.folder, self.schema, self.max_rows = folder, schema, max_rows
        self.folder.mkdir(parents=True, exist_ok=False)
        self.writer = None
        self.part_rows = 0
        self.total_rows = 0
        self.parts = []

    def write(self, records: list[dict[str, Any]]) -> None:
        if not records:
            return
        table = pa.Table.from_pylist(records, schema=self.schema)
        offset = 0
        while offset < len(table):
            if self.writer is None:
                self.path = self.folder / f"part-{len(self.parts):05d}.parquet"
                self.writer = pq.ParquetWriter(self.path, self.schema, compression="zstd")
                self.part_rows = 0
            count = min(self.max_rows - self.part_rows, len(table) - offset)
            self.writer.write_table(table.slice(offset, count), row_group_size=8192)
            offset += count
            self.part_rows += count
            self.total_rows += count
            if self.part_rows == self.max_rows:
                self._close_part()

    def _close_part(self):
        if self.writer is not None:
            self.writer.close()
            self.parts.append({"name": self.path.name, "rows": self.part_rows, "sha256": sha256_file(self.path)})
            self.writer = None

    def close(self):
        self._close_part()


def encode_split(config: dict[str, Any], split: str) -> dict[str, Any]:
    if split not in {"train", "validation", "test"}:
        raise ValueError("Unknown split")
    root = output_root(config)
    tokenizer = train_tokenizer(config)
    identity = {"tokenizer_sha256": tokenizer["model_sha256"],
                "clean_manifest_sha256": sha256_file(root / "clean_manifest.json"),
                "max_sequence_length": config["max_sequence_length"]}
    receipt = root / "encoded" / f"{split}_manifest.json"
    if receipt.exists():
        manifest = json.loads(receipt.read_text())
        if manifest["identity"] != identity:
            raise ValueError(f"Existing encoded {split} differs from the current release.")
        return manifest
    processor = spm.SentencePieceProcessor(model_file=str(root / "tokenizer/shared_bpe.model"))
    encoded = ShardWriter(root / "encoded" / f".{split}.partial", ENCODED_SCHEMA, config["encoded_shard_rows"])
    rejected = ShardWriter(root / "encoding_quarantine" / f".{split}.partial", REJECTION_SCHEMA, config["encoded_shard_rows"])
    stats = Counter()
    length_histogram = {"source": Counter(), "target": Counter()}
    started, last_progress = time.monotonic(), 0.0
    try:
        for file in sorted((root / "clean" / split).glob("*.parquet")):
            for batch in pq.ParquetFile(file).iter_batches(batch_size=config["encoding_batch_size"], columns=["pair_id", "source", "target"], use_threads=False):
                rows = batch.to_pydict()
                source_ids = processor.encode(rows["source"], out_type=int, add_bos=True, add_eos=True, num_threads=config["duckdb_threads"])
                target_ids = processor.encode(rows["target"], out_type=int, add_bos=True, add_eos=True, num_threads=config["duckdb_threads"])
                decoded_source = processor.decode(source_ids, num_threads=config["duckdb_threads"])
                decoded_target = processor.decode(target_ids, num_threads=config["duckdb_threads"])
                accepted_rows, rejected_rows = [], []
                for index, (src, tgt) in enumerate(zip(source_ids, target_ids)):
                    pair_id = rows["pair_id"][index]
                    stats["input_pairs"] += 1
                    reason = None
                    if config["unk_id"] in src or config["unk_id"] in tgt:
                        reason = "unknown_token"
                    elif decoded_source[index] != rows["source"][index] or decoded_target[index] != rows["target"][index]:
                        reason = "roundtrip_mismatch"
                    elif max(len(src), len(tgt)) > config["max_sequence_length"]:
                        reason = "token_length"
                    if reason:
                        stats[reason] += 1
                        rejected_rows.append({"pair_id": pair_id, "src_length": len(src), "tgt_length": len(tgt), "reason": reason})
                    else:
                        stats["accepted_pairs"] += 1
                        stats["source_tokens"] += len(src)
                        stats["target_tokens"] += len(tgt)
                        length_histogram["source"][str((len(src)//16)*16)] += 1
                        length_histogram["target"][str((len(tgt)//16)*16)] += 1
                        accepted_rows.append({"pair_id": pair_id, "src_ids": src, "tgt_ids": tgt, "src_length": len(src), "tgt_length": len(tgt)})
                encoded.write(accepted_rows)
                rejected.write(rejected_rows)
                if time.monotonic() - last_progress >= 20:
                    print(f"Encoded {split}: {stats['input_pairs']:,} pairs, {stats['accepted_pairs']:,} accepted; "
                          f"{time.monotonic()-started:.0f}s", flush=True)
                    last_progress = time.monotonic()
    finally:
        encoded.close()
        rejected.close()
    if not encoded.total_rows:
        raise ValueError(f"No encoded pairs accepted in {split}.")
    encoded.folder.rename(root / "encoded" / split)
    rejected.folder.rename(root / "encoding_quarantine" / split)
    manifest = {"identity": identity, "split": split, "statistics": dict(stats), "files": encoded.parts,
                "quarantine_files": rejected.parts, "length_histogram": {side: dict(hist) for side, hist in length_histogram.items()},
                "sequence_contract": "BOS + text IDs + EOS on both sides; no padding stored; maximum includes BOS/EOS",
                "truncation": "none: overlength and non-lossless pairs quarantined"}
    write_json(receipt, manifest)
    return manifest
