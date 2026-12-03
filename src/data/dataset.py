"""Memory-bounded PyTorch input adapters; no Transformer or training loop."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pyarrow.parquet as pq
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import IterableDataset, get_worker_info

from .common import sha256_file


class EncodedTranslationDataset(IterableDataset):
    """Read verified local token shards with bounded optional training shuffle."""

    def __init__(self, root: str | Path, split: str = "train", *, shuffle: bool | None = None,
                 seed: int = 42, shuffle_buffer: int = 4096, verify_checksums: bool = True):
        super().__init__()
        if split not in {"train", "validation", "test"}:
            raise ValueError("split must be train, validation or test")
        if shuffle_buffer < 1:
            raise ValueError("shuffle_buffer must be positive")
        self.root, self.split, self.seed = Path(root), split, seed
        self.shuffle = split == "train" if shuffle is None else shuffle
        self.shuffle_buffer, self.epoch = shuffle_buffer, 0
        self.verify_checksums = verify_checksums
        release = self.root / "release_manifest.json"
        if not release.exists() or json.loads(release.read_text())["status"] != "ready":
            raise ValueError("This data release has not passed validation. Run scripts/validate_data.py first.")
        release_info = json.loads(release.read_text())
        manifest_path = self.root / "encoded" / f"{split}_manifest.json"
        if sha256_file(manifest_path) != release_info["encoded_manifests_sha256"][split]:
            raise ValueError("Encoded manifest differs from the validated release.")
        self.manifest = json.loads(manifest_path.read_text())
        self.files = [self.root / "encoded" / split / entry["name"] for entry in self.manifest["files"]]
        self.file_checksums = {entry["name"]: entry["sha256"] for entry in self.manifest["files"]}
        if not all(path.is_file() for path in self.files):
            raise FileNotFoundError("An encoded data shard is missing.")

    def __len__(self):
        return self.manifest["statistics"]["accepted_pairs"]

    def set_epoch(self, epoch: int):
        """Call before each epoch; use persistent_workers=False when using workers."""
        if epoch < 0:
            raise ValueError("epoch must be nonnegative")
        self.epoch = epoch

    def __iter__(self):
        worker = get_worker_info()
        worker_id, workers = (worker.id, worker.num_workers) if worker else (0, 1)
        files = list(self.files)
        rng = random.Random(self.seed + 1000003 * self.epoch)
        if self.shuffle:
            rng.shuffle(files)
        files = files[worker_id::workers]
        rng.seed(self.seed + 1000003 * self.epoch + worker_id)
        buffer = []
        for path in files:
            if self.verify_checksums and sha256_file(path) != self.file_checksums[path.name]:
                raise ValueError(f"Encoded shard differs from the validated release: {path.name}")
            for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=["pair_id", "src_ids", "tgt_ids"], use_threads=False):
                for row in batch.to_pylist():
                    if not self.shuffle:
                        yield row
                    elif len(buffer) < self.shuffle_buffer:
                        buffer.append(row)
                    else:
                        slot = rng.randrange(len(buffer))
                        yield buffer[slot]
                        buffer[slot] = row
        if self.shuffle:
            rng.shuffle(buffer)
            yield from buffer


def collate_translation(batch, *, pad_id: int = 0, bos_id: int = 2, eos_id: int = 3):
    """Teacher forcing, dynamic padding, and Boolean masks (True = blocked)."""
    if not batch:
        raise ValueError("Cannot collate an empty batch")
    sources, targets = [], []
    for example in batch:
        source = torch.as_tensor(example["src_ids"], dtype=torch.long)
        target = torch.as_tensor(example["tgt_ids"], dtype=torch.long)
        for tokens in (source, target):
            if tokens.ndim != 1 or len(tokens) < 3:
                raise ValueError("Each sequence needs BOS, at least one text token, and EOS")
            if tokens[0].item() != bos_id or tokens[-1].item() != eos_id or pad_id in tokens:
                raise ValueError("Sequences must have valid BOS/EOS and no stored padding")
        sources.append(source)
        targets.append(target)
    src_input = pad_sequence(sources, batch_first=True, padding_value=pad_id)
    tgt_input = pad_sequence([tokens[:-1] for tokens in targets], batch_first=True, padding_value=pad_id)
    tgt_output = pad_sequence([tokens[1:] for tokens in targets], batch_first=True, padding_value=pad_id)
    return {
        "pair_ids": [item["pair_id"] for item in batch],
        "src_input": src_input, "tgt_input": tgt_input, "tgt_output": tgt_output,
        "src_key_padding_mask": src_input.eq(pad_id),
        "tgt_key_padding_mask": tgt_input.eq(pad_id),
        "tgt_causal_mask": torch.ones((tgt_input.size(1), tgt_input.size(1)), dtype=torch.bool).triu(1),
        "ntokens": int(tgt_output.ne(pad_id).sum().item()),
    }
