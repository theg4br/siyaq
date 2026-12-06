"""Bounded mixed-domain warm start, separate from exact UN-stream resume."""

from __future__ import annotations

import json
import math
import random
import time
from itertools import islice
from pathlib import Path

import sentencepiece as spm
import torch
from torch.utils.data import DataLoader

from data.common import ROOT, sha256_file, write_json
from data.dataset import EncodedTranslationDataset, collate_translation
from data.supplemental import load_prepared, text_key
from evaluation.decoding import greedy_decode
from .checkpoints import load_model_checkpoint, save_checkpoint
from .continuation import capture_rng, make_scheduler
from .engine import evaluate_batches, seed_everything, train_batches


def mixed_batches(supplement, rehearsal, *, half_batch=4, seed=42):
    """Seeded independent cycling pools; exactly half of each batch is synthetic."""
    if not supplement or not rehearsal or half_batch < 1:
        raise ValueError("Two nonempty training pools and a positive half-batch are required")

    def cycle(rows, offset):
        rng = random.Random(seed + offset)
        while True:
            order = list(range(len(rows)))
            rng.shuffle(order)
            for index in order:
                yield rows[index]

    synthetic, un = cycle(supplement, 0), cycle(rehearsal, 1)
    while True:
        yield collate_translation(list(islice(synthetic, half_batch)) + list(islice(un, half_batch)))


def select_candidate(general_loss, un_loss, *, baseline_un, best_general, retention_tolerance=0.10):
    """A lower synthetic validation NLL is eligible only within the UN loss guard."""
    return (all(math.isfinite(value) for value in (general_loss, un_loss, baseline_un, best_general))
            and un_loss <= baseline_un * (1 + retention_tolerance) and general_loss < best_general)


def generation_report(model, rows, processor, device, *, batch_size=8, max_new_tokens=48):
    examples = []
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        encoded = collate_translation(batch)["src_input"].to(device)
        outputs = greedy_decode(model, encoded, max_new_tokens=max_new_tokens).tolist()
        for row, ids in zip(batch, outputs):
            prediction = processor.decode([token for token in ids if token not in (0, 2, 3)])
            examples.append({"pair_id": row["pair_id"], "source": row["source"],
                             "reference": row["target"], "prediction": prediction,
                             "normalized_exact": text_key(prediction) == text_key(row["target"]),
                             "limit_reached": 3 not in ids})
    return {"pairs": len(examples), "normalized_exact_matches": sum(row["normalized_exact"] for row in examples),
            "examples": examples, "interpretation": "One-reference exact match is not semantic translation accuracy"}


def run_adaptation(checkpoint, prepared_dir, output_dir, *, un_dir=None, steps=1000,
                   max_wall_seconds=900, learning_rate=0.0002, validate_every=250, device=None):
    if steps < 1 or max_wall_seconds < 1 or validate_every < 1 or not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("Positive finite experiment bounds are required")
    started = time.perf_counter()
    checkpoint, prepared_dir, output_dir = map(Path, (checkpoint, prepared_dir, output_dir))
    un_dir = Path(un_dir or ROOT / "data/processed/un_pc_en_ar")
    if output_dir.exists():
        raise FileExistsError("Experiment output must be a new directory")
    manifest, pools = load_prepared(prepared_dir)
    release_hash = sha256_file(un_dir / "release_manifest.json")
    tokenizer_path = un_dir / "tokenizer/shared_bpe.model"
    identities = {"release_manifest_sha256": release_hash, "tokenizer_sha256": sha256_file(tokenizer_path)}
    if any(manifest[key] != value for key, value in identities.items()):
        raise ValueError("Prepared supplement differs from the frozen release or tokenizer")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    seed_everything(42)
    torch.set_num_threads(1)
    model, previous = load_model_checkpoint(checkpoint, device)
    if any(previous.get(key) != value for key, value in identities.items()):
        raise ValueError("Warm-start checkpoint has incompatible release identity")
    audit = manifest["audit"]
    if (previous.get("training_state_version") != 1 or previous["training_state"]["epoch"] != 0
            or previous["experiment_config"]["seed"] != audit["train_seed"]
            or audit["train_epoch"] != 0 or audit["shuffle_buffer"] != 4096
            or previous["training_state"]["batches_seen"] * previous["experiment_config"]["batch_size"]
            > audit["consumed_train_prefix"]):
        raise ValueError("Prepared overlap audit does not cover this base checkpoint's consumed stream")
    model_config, base_steps = previous["model_config"], previous["completed_steps"]
    if previous.get("model_implementation_sha256") != sha256_file(ROOT / "src/models/transformer.py"):
        raise ValueError("Model implementation differs from the warm-start checkpoint")
    if previous.get("data_reader_sha256") != sha256_file(ROOT / "src/data/dataset.py"):
        raise ValueError("UN stream reader differs from the audited prefix")
    del previous
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    validation_batches = [collate_translation(pools["validation"][i:i + 8])
                          for i in range(0, len(pools["validation"]), 8)]
    un_validation = list(islice(DataLoader(EncodedTranslationDataset(un_dir, "validation", shuffle=False),
                                         batch_size=8, collate_fn=collate_translation, num_workers=0,
                                         generator=torch.Generator().manual_seed(42)), 16))

    def metrics():
        return {"general_validation": evaluate_batches(model, validation_batches, device,
                                                        max_batches=len(validation_batches)),
                "un_validation_128": evaluate_batches(model, un_validation, device, max_batches=16)}

    baseline = metrics()
    demonstration_sources = {"how are u", "How are you?", "Hello.", "Thank you.", "What is your name?",
                             "The committee approved the resolution.", "The meeting will begin tomorrow."}
    demonstrations = [row for row in pools["train"] if row["source"] in demonstration_sources]
    baseline_generation = {"test": generation_report(model, pools["test"], processor, device),
                           "training_demonstrations": generation_report(model, demonstrations, processor, device)}
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, betas=(0.9, 0.98), eps=1e-9,
                                  weight_decay=0.0001)
    scheduler = make_scheduler(optimizer, 50)
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    config = {"steps": steps, "max_wall_seconds": max_wall_seconds, "peak_learning_rate": learning_rate,
              "warmup_steps": 50, "batch_size": 8, "synthetic_per_batch": 4, "un_per_batch": 4,
              "seed": 42, "label_smoothing": 0.1, "max_grad_norm": 1.0,
              "validate_every": validate_every, "un_nll_retention_tolerance": 0.10,
              "optimizer_policy": "Fresh AdamW, scheduler and scaler; model weights only warm-start",
              "selection": "Minimum general validation NLL within 10 percent UN-128 NLL regression; test never used"}
    output_dir.mkdir(parents=True, exist_ok=False)
    write_json(output_dir / "config.json", config)
    best_loss, best_checkpoint, last_checkpoint = baseline["general_validation"]["loss"], None, None
    validation_history, history = [], []
    stop_reason = "max_steps"
    print("Baseline:", json.dumps(baseline), flush=True)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    def after_step(record):
        nonlocal best_loss, best_checkpoint, last_checkpoint, stop_reason
        history.append(record)
        timed_out = time.perf_counter() - started >= max_wall_seconds
        final = record["step"] == steps or timed_out
        if record["step"] % validate_every == 0 or final:
            measured = metrics()
            eligible = select_candidate(measured["general_validation"]["loss"],
                                        measured["un_validation_128"]["loss"],
                                        baseline_un=baseline["un_validation_128"]["loss"], best_general=best_loss)
            validation_history.append({"step": record["step"], "selected": eligible, **measured})
            print("Validation:", json.dumps(validation_history[-1]), flush=True)
            if eligible or final:
                path = output_dir / f"step_{record['step']:07d}.pt"
                save_checkpoint(path, model, model_config, optimizer, **identities,
                                completed_steps=base_steps + record["step"], adaptation_steps=record["step"],
                                base_completed_steps=base_steps, base_checkpoint_sha256=sha256_file(checkpoint),
                                supplemental_manifest_sha256=sha256_file(prepared_dir / "manifest.json"),
                                experiment_type="mixed_synthetic_warm_start_not_exact_resume", smoke_only=False,
                                experiment_config=config, scheduler_state_dict=scheduler.state_dict(),
                                scaler_state_dict=scaler.state_dict(), rng_state=capture_rng(device.type == "cuda"),
                                model_implementation_sha256=sha256_file(ROOT / "src/models/transformer.py"),
                                data_reader_sha256=sha256_file(ROOT / "src/data/dataset.py"))
                last_checkpoint = str(path.resolve())
                if eligible:
                    best_checkpoint, best_loss = last_checkpoint, measured["general_validation"]["loss"]
            write_json(output_dir / "progress.json", {"last_step": record["step"], "best_checkpoint": best_checkpoint,
                                                       "validation_history": validation_history})
            model.train()
        if timed_out:
            stop_reason = "max_wall_seconds_soft_limit"
            return False
        return True

    train_batches(model, mixed_batches(pools["train"], pools["un_rehearsal"]), optimizer, device,
                  max_steps=steps, scaler=scaler, scheduler=scheduler, on_step=after_step, log_every=100)
    # Reload exactly the validation-selected snapshot, not the final weights by accident.
    selected = best_checkpoint
    if selected is not None:
        snapshot = torch.load(selected, map_location="cpu", weights_only=True)
        model.load_state_dict(snapshot["model_state_dict"], strict=True)
        del snapshot
    else:
        snapshot = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(snapshot["model_state_dict"], strict=True)
        del snapshot
    final_metrics = metrics()
    test_batches = [collate_translation(pools["test"][i:i + 8]) for i in range(0, len(pools["test"]), 8)]
    final_metrics["general_test"] = evaluate_batches(model, test_batches, device, max_batches=len(test_batches))
    final_generation = {"test": generation_report(model, pools["test"], processor, device),
                        "training_demonstrations": generation_report(model, demonstrations, processor, device)}
    report = {"status": "completed", "experiment_type": "mixed_synthetic_warm_start_not_exact_resume",
              "base_checkpoint": str(checkpoint.resolve()), "base_checkpoint_sha256": sha256_file(checkpoint),
              "base_completed_steps": base_steps, "adaptation_steps": len(history), "stop_reason": stop_reason,
              "elapsed_seconds": time.perf_counter() - started, "device": str(device), "config": config,
              "prepared_data": str(prepared_dir.resolve()),
              "supplemental_manifest_sha256": sha256_file(prepared_dir / "manifest.json"),
              "selected_checkpoint": selected, "last_checkpoint": last_checkpoint,
              "selected_checkpoint_sha256": sha256_file(Path(selected)) if selected else None,
              "exposures": {"synthetic": len(history) * 4, "un_rehearsal": len(history) * 4},
              "unique_pool_sizes": {key: len(value) for key, value in pools.items()},
              "baseline": baseline, "selected_metrics": final_metrics, "validation_history": validation_history,
              "baseline_generation": baseline_generation, "selected_generation": final_generation,
              "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
              "serving_changed": False,
              "limitations": ["Synthetic pairs require independent human review", "Tiny topic-disjoint test is not a general benchmark",
                              "Known failing prompts are now training demonstrations, not unseen evaluation",
                              "UN retention is measured on 128 pairs, not the complete validation corpus",
                              "No exact resume for this new experiment; do not use the UN continuation runner on its checkpoint"],
              **identities}
    write_json(output_dir / "history.json", history)
    write_json(output_dir / "report.json", report)
    return report
