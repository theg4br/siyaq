"""Read-only checkpoint evaluation with explicit scope and bounded generation."""

import json
import math
import time
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import DataLoader

from data.common import sha256_file
from data.dataset import EncodedTranslationDataset, collate_translation
from training.checkpoints import load_model_checkpoint
from training.engine import evaluate_batches
from .decoding import greedy_decode


def evaluate_checkpoint(checkpoint, data_dir, *, device="cpu", split="validation",
                        batch_size=8, max_batches=16, generate_examples=8, max_new_tokens=64):
    """max_batches=None explicitly evaluates the whole selected split."""
    if split not in ("validation", "test"):
        raise ValueError("Evaluation uses validation or explicitly selected test")
    if batch_size < 1 or (max_batches is not None and max_batches < 1):
        raise ValueError("Positive evaluation batch bounds are required")
    if not 0 <= generate_examples <= 100:
        raise ValueError("generate_examples must be in 0..100")
    started = time.perf_counter()
    device, data_dir = torch.device(device), Path(data_dir)
    release_path = data_dir / "release_manifest.json"
    tokenizer_path = data_dir / "tokenizer/shared_bpe.model"
    release = json.loads(release_path.read_text())
    model, metadata = load_model_checkpoint(checkpoint, device)
    identities = {"release_manifest_sha256": sha256_file(release_path),
                  "tokenizer_sha256": sha256_file(tokenizer_path)}
    if (release["status"] != "ready"
            or release["tokenizer_model_sha256"] != identities["tokenizer_sha256"]
            or any(metadata.get(key) != value for key, value in identities.items())):
        raise ValueError("Checkpoint, tokenizer and ready release identities must match")
    if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
        raise ValueError("Non-finite checkpoint weights")
    if not 1 <= max_new_tokens < model.max_length:
        raise ValueError("Generation cap must fit the checkpoint's positional capacity")
    # Optimizer state is unnecessary for evaluation and can be large on CPU.
    completed_steps = metadata.get("completed_steps")
    del metadata
    dataset = EncodedTranslationDataset(data_dir, split=split, shuffle=False)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=0, collate_fn=collate_translation)
    selected, evaluated_pairs = [], 0

    def observed_batches():
        nonlocal evaluated_pairs
        for batch in loader:
            evaluated_pairs += len(batch["pair_ids"])
            for index, pair_id in enumerate(batch["pair_ids"]):
                if len(selected) < generate_examples:
                    selected.append({"pair_id": pair_id,
                                     "src_ids": batch["src_input"][index].tolist(),
                                     "tgt_ids": batch["tgt_output"][index].tolist()})
            yield batch

    cap = max_batches if max_batches is not None else math.ceil(len(dataset) / batch_size)
    metrics = evaluate_batches(model, observed_batches(), device, max_batches=cap)
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))

    def decode(ids):
        return processor.decode([token for token in ids if token not in (0, 2, 3)])

    examples = []
    for row in selected:
        source = [token for token in row["src_ids"] if token != 0]
        generated = greedy_decode(model, torch.tensor([source], device=device), max_new_tokens=max_new_tokens)[0].tolist()
        examples.append({"pair_id": row["pair_id"], "source": decode(source),
                         "reference": decode(row["tgt_ids"]), "generated": decode(generated),
                         "limit_reached": 3 not in generated[1:]})
    return {"status": "completed", "checkpoint": str(Path(checkpoint).resolve()),
            "checkpoint_sha256": sha256_file(Path(checkpoint)), "completed_steps": completed_steps,
            "split": split, "full_split": evaluated_pairs == len(dataset),
            "available_pairs": len(dataset), "evaluated_pairs": evaluated_pairs,
            "requested_max_batches": max_batches, "batch_size": batch_size, "metrics": metrics,
            "generation": {"method": "greedy", "max_new_tokens": max_new_tokens,
                           "scope": "first evaluated examples; qualitative diagnostics, not corpus metrics",
                           "examples": examples},
            "device": str(device), "torch_version": str(torch.__version__),
            "elapsed_seconds": time.perf_counter() - started, **identities,
            "limitations": ["Teacher-forced NLL and token accuracy are not translation quality",
                            "No BLEU/chrF or checkpoint selection performed",
                            "No optimizer updates or release rewriting"]}
