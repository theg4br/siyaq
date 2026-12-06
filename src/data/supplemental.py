"""Auditable small synthetic supplements; never modify the frozen UN release."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from itertools import islice
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
import sentencepiece as spm

from .cleaning import DIGIT_FROM, DIGIT_TO, normalize_text
from .common import sha256_file, write_json
from .dataset import EncodedTranslationDataset

SPLITS = ("train", "validation", "test")


def text_key(text):
    """Ignore case, marks, punctuation and digit glyphs for overlap checks."""
    text = normalize_text(text).casefold().translate(str.maketrans(DIGIT_FROM, DIGIT_TO))
    text = "".join(char for char in text if not unicodedata.category(char).startswith("M"))
    return " ".join("".join(char if char.isalnum() else " " for char in text).split())


def load_seeds(folder):
    rows, groups, sources, targets = [], set(), {}, {}
    files = sorted(Path(folder).glob("seed_*.json"))
    if not files:
        raise ValueError("No seed files")
    for path in files:
        document = json.loads(path.read_text(encoding="utf-8"))
        if document["schema_version"] != 1 or "Assistant-authored" not in document["provenance"]:
            raise ValueError("Missing synthetic provenance or unsupported schema")
        for group in document["groups"]:
            split, group_id = group["split"], group["id"]
            if split not in SPLITS or not group_id or group_id in groups or not group["pairs"]:
                raise ValueError("Invalid split, empty group or repeated group ID")
            groups.add(group_id)
            for index, pair in enumerate(group["pairs"]):
                if not isinstance(pair, list) or len(pair) != 2:
                    raise ValueError("A pair must contain exactly two texts")
                if any(not isinstance(text, str) or "\ufffd" in text or
                       any(unicodedata.category(char) == "Cc" and not char.isspace() for char in text)
                       for text in pair):
                    raise ValueError("Invalid text or Unicode")
                source, target = map(normalize_text, pair)
                if any(not text or len(text) > 2000 or re.search(r"[<>]", text) for text in (source, target)):
                    raise ValueError("Empty, overlong or reserved text")
                if not any("LATIN" in unicodedata.name(c, "") for c in source):
                    raise ValueError("Source needs Latin text")
                if not any("ARABIC" in unicodedata.name(c, "") for c in target):
                    raise ValueError("Target needs Arabic text")
                skey, tkey = text_key(source), text_key(target)
                if not skey or not tkey or skey == tkey or skey in sources:
                    raise ValueError("Duplicate or invalid normalized source")
                if tkey in targets and targets[tkey] != split:
                    raise ValueError("Target overlap across supplemental splits")
                sources[skey], targets[tkey] = split, split
                rows.append({"pair_id": f"synthetic:{group_id}:{index:03d}", "group": group_id,
                             "domain": group["domain"], "split": split, "source": source,
                             "target": target, "provenance": document["provenance"]})
    return rows, {path.name: sha256_file(path) for path in files}


def overlaps(row, source_keys, target_keys):
    return text_key(row["source"]) in source_keys or text_key(row["target"]) in target_keys


def quarantine_groups(rows, contaminated_groups, reason):
    kept, rejected = [], []
    for row in rows:
        if row["group"] in contaminated_groups:
            rejected.append({**row, "reason": reason})
        else:
            kept.append(row)
    return kept, rejected


def prepare_supplement(source_dir, un_dir, output_dir, *, consumed_prefix=240000, rehearsal_pairs=4096):
    """Audit evaluated UN splits and a bounded trained prefix, then encode locally."""
    if consumed_prefix < 0 or rehearsal_pairs < 1:
        raise ValueError("Invalid audit or rehearsal bounds")
    un_dir, output_dir = Path(un_dir), Path(output_dir)
    if output_dir.exists():
        raise FileExistsError("Supplement output must be a new directory")
    rows, source_hashes = load_seeds(source_dir)
    original_counts = dict(Counter(row["split"] for row in rows))
    release_path = un_dir / "release_manifest.json"
    release = json.loads(release_path.read_text())
    tokenizer_path = un_dir / "tokenizer/shared_bpe.model"
    tokenizer_hash = sha256_file(tokenizer_path)
    if release["status"] != "ready" or release["tokenizer_model_sha256"] != tokenizer_hash:
        raise ValueError("Frozen release or tokenizer verification failed")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    if [processor.pad_id(), processor.unk_id(), processor.bos_id(), processor.eos_id()] != [0, 1, 2, 3]:
        raise ValueError("Unexpected special token contract")

    def decode(row):
        return {"source": processor.decode([i for i in row["src_ids"] if i not in (0, 2, 3)]),
                "target": processor.decode([i for i in row["tgt_ids"] if i not in (0, 2, 3)])}

    # Audit against tokenizer-decoded text on both sides, including seed text.
    def encoded_keys(row):
        return (text_key(processor.decode(processor.encode(row["source"]))),
                text_key(processor.decode(processor.encode(row["target"]))))

    seed_keys = {row["pair_id"]: encoded_keys(row) for row in rows}
    un_holdout_sources, un_holdout_targets, audit_counts = set(), set(), {}
    for split in ("validation", "test"):
        count = 0
        for row in EncodedTranslationDataset(un_dir, split, shuffle=False):
            decoded = decode(row)
            un_holdout_sources.add(text_key(decoded["source"]))
            un_holdout_targets.add(text_key(decoded["target"]))
            count += 1
        audit_counts[split] = count
    quarantine, kept = [], []
    for row in rows:
        source_key, target_key = seed_keys[row["pair_id"]]
        if row["split"] == "train" and (source_key in un_holdout_sources or target_key in un_holdout_targets):
            quarantine.append({**row, "reason": "overlaps_un_holdout"})
        else:
            kept.append(row)
    rows = kept
    holdout_rows = [row for row in rows if row["split"] != "train"]
    holdout_sources = {seed_keys[row["pair_id"]][0] for row in holdout_rows}
    holdout_targets = {seed_keys[row["pair_id"]][1] for row in holdout_rows}
    contaminated = set()
    train_stream = iter(EncodedTranslationDataset(un_dir, "train", seed=42))
    scanned = 0
    for encoded in islice(train_stream, consumed_prefix):
        decoded = decode(encoded)
        source_key, target_key = text_key(decoded["source"]), text_key(decoded["target"])
        if source_key in holdout_sources or target_key in holdout_targets:
            contaminated.update(row["group"] for row in holdout_rows
                                if source_key == seed_keys[row["pair_id"]][0]
                                or target_key == seed_keys[row["pair_id"]][1])
        scanned += 1
    if scanned != consumed_prefix:
        raise ValueError("Audit prefix exceeds available training stream")
    rows, rejected = quarantine_groups(rows, contaminated, "group_overlaps_previously_consumed_un_prefix")
    quarantine.extend(rejected)
    rehearsal, rehearsal_seen, rehearsal_scanned = [], set(), 0
    for encoded in train_stream:
        rehearsal_scanned += 1
        if max(len(encoded["src_ids"]), len(encoded["tgt_ids"])) > 128:
            continue
        decoded = decode(encoded)
        keys = text_key(decoded["source"]), text_key(decoded["target"])
        if (keys[0] in holdout_sources or keys[1] in holdout_targets or keys in rehearsal_seen
                or keys[0] in un_holdout_sources or keys[1] in un_holdout_targets):
            continue
        rehearsal_seen.add(keys)
        rehearsal.append({**encoded, **decoded, "group": "un_rehearsal", "domain": "un",
                          "split": "train", "provenance": "Frozen UN release training stream"})
        if len(rehearsal) == rehearsal_pairs:
            break
    if len(rehearsal) != rehearsal_pairs:
        raise ValueError("Insufficient non-overlapping UN rehearsal pairs")
    encoded_rows = []
    for row in rows:
        src = processor.encode(row["source"], add_bos=True, add_eos=True)
        tgt = processor.encode(row["target"], add_bos=True, add_eos=True)
        if 1 in src or 1 in tgt or max(len(src), len(tgt)) > 256:
            quarantine.append({**row, "reason": "unknown_token_or_overlength_not_truncated"})
        else:
            encoded_rows.append({**row, "src_ids": src, "tgt_ids": tgt})
    counts = dict(Counter(row["split"] for row in encoded_rows))
    if any(counts.get(split, 0) == 0 for split in SPLITS):
        raise ValueError("A supplemental split is empty after quarantine")
    output_dir.mkdir(parents=True, exist_ok=False)
    files = {}
    for split in SPLITS:
        path = output_dir / f"{split}.parquet"
        pq.write_table(pa.Table.from_pylist([row for row in encoded_rows if row["split"] == split]), path)
        files[path.name] = sha256_file(path)
    path = output_dir / "un_rehearsal.parquet"
    pq.write_table(pa.Table.from_pylist(rehearsal), path)
    files[path.name] = sha256_file(path)
    write_json(output_dir / "quarantine.json", quarantine)
    manifest = {"schema_version": 1, "status": "structurally_validated_not_human_reviewed",
                "provenance": "Assistant-authored synthetic EN to MSA pairs",
                "source_files_sha256": source_hashes, "input_counts": original_counts,
                "counts": counts, "quarantined_pairs": len(quarantine),
                "quarantine_sha256": sha256_file(output_dir / "quarantine.json"),
                "groups": {split: sorted({row["group"] for row in encoded_rows if row["split"] == split})
                           for split in SPLITS}, "files_sha256": files,
                "tokenizer_sha256": tokenizer_hash, "release_manifest_sha256": sha256_file(release_path),
                "audit": {"un_holdout_counts": audit_counts, "consumed_train_prefix": scanned,
                          "train_seed": 42, "train_epoch": 0, "shuffle_buffer": 4096,
                          "rehearsal_scanned_after_prefix": rehearsal_scanned,
                          "rehearsal_pairs": len(rehearsal), "rehearsal_max_tokens": 128,
                          "scope": "Not a full UN training-corpus overlap audit; no semantic deduplication"}}
    write_json(output_dir / "manifest.json", manifest)
    return manifest


def load_prepared(folder):
    folder = Path(folder)
    manifest = json.loads((folder / "manifest.json").read_text())
    for name, expected in manifest["files_sha256"].items():
        if sha256_file(folder / name) != expected:
            raise ValueError(f"Supplement checksum mismatch: {name}")
    return manifest, {name: pq.read_table(folder / f"{name}.parquet").to_pylist()
                      for name in (*SPLITS, "un_rehearsal")}
