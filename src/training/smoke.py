"""A deliberately tiny real-data experiment, not full-corpus training."""

from __future__ import annotations

import json
import time
from itertools import islice, repeat
from pathlib import Path

import sentencepiece as spm
import torch

from data.common import ROOT, sha256_file, write_json
from data.dataset import EncodedTranslationDataset, collate_translation
from evaluation.decoding import greedy_decode
from models import Transformer
from .checkpoints import load_model_checkpoint, save_checkpoint
from .engine import evaluate_batches, seed_everything, to_device, train_batches


def select_small_batch(data_dir, split, *, batch_size, max_tokens, max_scan):
    """Select complete short pairs; never truncate source or target sequences."""
    dataset = EncodedTranslationDataset(data_dir, split=split, shuffle=False)
    examples = []
    for row in islice(dataset, max_scan):
        if max(len(row["src_ids"]), len(row["tgt_ids"])) <= max_tokens:
            examples.append(row)
            if len(examples) == batch_size:
                return collate_translation(examples)
    raise ValueError(f"Not enough complete short {split} pairs within max_scan={max_scan}")


def run_smoke(config, output_dir, *, data_dir=None, device=None):
    """Fresh 20-step-by-default run with held-out diagnostics and checkpoint reload."""
    started = time.perf_counter()
    if not 1 <= config["steps"] <= 200 or not 1 <= config["batch_size"] <= 8:
        raise ValueError("Smoke runs require 1..200 steps and 1..8 examples")
    if not 4 <= config["max_example_tokens"] <= 128 or not 1 <= config["max_scan_examples"] <= 10000:
        raise ValueError("Smoke selection bounds exceeded")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(config["seed"])
    data_dir = Path(data_dir or ROOT / "data/processed/un_pc_en_ar")
    release_path = data_dir / "release_manifest.json"
    release = json.loads(release_path.read_text())
    tokenizer_path = data_dir / "tokenizer/shared_bpe.model"
    if release["status"] != "ready" or sha256_file(tokenizer_path) != release["tokenizer_model_sha256"]:
        raise ValueError("Validated release and unchanged tokenizer are required")
    model_config = config["model"]
    if (model_config["src_vocab_size"] != release["vocab_size"]
            or model_config["trg_vocab_size"] != release["vocab_size"]
            or model_config["src_pad_idx"] != release["special_ids"]["pad"]
            or model_config["trg_pad_idx"] != release["special_ids"]["pad"]):
        raise ValueError("Model vocabulary and PAD settings must match the data release")
    selection = {"batch_size": config["batch_size"], "max_tokens": config["max_example_tokens"],
                 "max_scan": config["max_scan_examples"]}
    train = select_small_batch(data_dir, "train", **selection)
    validation = select_small_batch(data_dir, "validation", **selection)
    if set(train["pair_ids"]) & set(validation["pair_ids"]):
        raise ValueError("Training and validation IDs overlap")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", config)
    model = Transformer(**model_config).to(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["learning_rate"],
                                  betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0)
    metric_options = {"pad_id": release["special_ids"]["pad"], "label_smoothing": config["label_smoothing"]}
    before = evaluate_batches(model, [train], device, **metric_options)
    validation_before = evaluate_batches(model, [validation], device, **metric_options)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_started = time.perf_counter()
    history = train_batches(model, repeat(train), optimizer, device, max_steps=config["steps"],
                            use_amp=config["use_amp"], **metric_options)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    training_seconds = time.perf_counter() - training_started
    after = evaluate_batches(model, [train], device, **metric_options)
    validation_after = evaluate_batches(model, [validation], device, **metric_options)
    checkpoint = folder / "model.pt"
    save_checkpoint(checkpoint, model, model_config, optimizer, completed_steps=len(history),
                    tokenizer_sha256=release["tokenizer_model_sha256"],
                    release_manifest_sha256=sha256_file(release_path),
                    smoke_only=True, experiment_config=config)
    restored, _ = load_model_checkpoint(checkpoint, device)
    restored.eval()
    sample = to_device(train, device)
    with torch.inference_mode():
        expected = model(sample["src_input"], sample["tgt_input"])
        actual = restored(sample["src_input"], sample["tgt_input"])
        torch.testing.assert_close(actual.cpu(), expected.cpu())
    del restored, expected, actual
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    generated = greedy_decode(model, sample["src_input"], max_new_tokens=min(32, model.max_length - 1))

    def decode(ids):
        return processor.decode([int(token) for token in ids if int(token) not in (0, 2, 3)])

    examples = [{"pair_id": pair_id, "source": decode(train["src_input"][i].tolist()),
                 "reference": decode(train["tgt_output"][i].tolist()),
                 "generated": decode(generated[i].tolist())}
                for i, pair_id in enumerate(train["pair_ids"])]
    checks = {"finite_losses_and_gradients": True, "bounded_steps_completed": len(history) == config["steps"],
              "train_loss_decreased": after["loss"] < before["loss"],
              "checkpoint_reload_matches": True, "heldout_pair_ids_disjoint": True}
    report = {"status": "PASS" if all(checks.values()) else "FAIL", "purpose": "tiny fixed-batch smoke test, not translation quality",
              "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
              "torch_version": torch.__version__, "parameters": sum(p.numel() for p in model.parameters()),
              "config": config, "train_pair_ids": train["pair_ids"], "validation_pair_ids": validation["pair_ids"],
              "train_before": before, "train_after": after,
              "validation_before": validation_before, "validation_after": validation_after,
              "training_seconds": training_seconds, "elapsed_seconds": time.perf_counter() - started,
              "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0,
              "history": history, "checks": checks, "examples": examples,
              "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": sha256_file(checkpoint),
              "tokenizer_sha256": release["tokenizer_model_sha256"],
              "release_manifest_sha256": sha256_file(release_path),
              "limitations": ["Only two short pairs by default", "Held-out diagnostic is only one tiny batch",
                              "Token accuracy uses teacher forcing, not BLEU", "No test split used", "No pretrained weights"]}
    write_json(folder / "report.json", report)
    if report["status"] != "PASS":
        raise RuntimeError(f"Smoke acceptance failed; inspect {folder / 'report.json'}")
    print(f"PASS: train loss {before['loss']:.4f} -> {after['loss']:.4f}; {training_seconds:.2f}s training", flush=True)
    return report
