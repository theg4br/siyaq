"""Bounded real-data training with explicit warm starts and stateful resume."""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from itertools import islice
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.common import ROOT, sha256_file, write_json
from data.dataset import EncodedTranslationDataset, collate_translation
from models import Transformer
from .checkpoints import load_model_checkpoint, save_checkpoint
from .engine import evaluate_batches, seed_everything, train_batches


def validate_config(config):
    for key in ("max_steps", "max_wall_seconds", "batch_size", "warmup_steps",
                "validation_batches", "validate_every", "log_every"):
        if not isinstance(config[key], int) or isinstance(config[key], bool) or config[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if not 0 <= config["label_smoothing"] < 1:
        raise ValueError("Invalid label smoothing")
    for key in ("peak_learning_rate", "max_grad_norm"):
        if not math.isfinite(config[key]) or config[key] <= 0:
            raise ValueError(f"Invalid {key}")
    accumulation = config.get("accumulation_steps", 1)
    if not isinstance(accumulation, int) or isinstance(accumulation, bool) or accumulation < 1:
        raise ValueError("accumulation_steps must be a positive integer")


def config_signature(config):
    critical = {key: value for key, value in config.items()
                if key not in ("max_steps", "max_wall_seconds", "log_every")}
    # Preserve legacy signatures when accumulation is explicitly disabled.
    if critical.get("accumulation_steps") == 1:
        critical.pop("accumulation_steps")
    return hashlib.sha256(json.dumps(critical, sort_keys=True).encode()).hexdigest()


def make_scheduler(optimizer, warmup_steps):
    def factor(index):
        step = max(1, index + 1)
        return min(step / warmup_steps, math.sqrt(warmup_steps / step))
    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def capture_rng(include_cuda=False):
    return {"python": random.getstate(), "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if include_cuda and torch.cuda.is_available() else []}


def restore_rng(state):
    random.setstate(state["python"])
    torch.set_rng_state(state["torch"])
    if state["cuda"]:
        if not torch.cuda.is_available():
            raise ValueError("CUDA RNG checkpoint requires CUDA to resume")
        torch.cuda.set_rng_state_all(state["cuda"])


def training_batches(dataset, batch_size, state, seed):
    """Recreate the epoch stream, skipping previously consumed whole batches."""
    while True:
        dataset.set_epoch(state["epoch"])
        loader = DataLoader(dataset, batch_size=batch_size, collate_fn=collate_translation,
                            num_workers=0, generator=torch.Generator().manual_seed(seed + state["epoch"]))
        skip, seen = state["batches_seen"], 0
        for seen, batch in enumerate(loader, 1):
            if seen <= skip:
                continue
            state["batches_seen"] = seen
            yield batch
        if seen < skip or seen == 0:
            raise ValueError("Empty dataset or checkpoint position outside the epoch")
        state["epoch"] += 1
        state["batches_seen"] = 0


def run_training(config, output_dir, *, init_checkpoint=None, resume=None, fresh=False,
                 data_dir=None, device=None):
    validate_config(config)
    if sum((init_checkpoint is not None, resume is not None, bool(fresh))) != 1:
        raise ValueError("Select exactly one of fresh, init_checkpoint or resume")
    started = time.perf_counter()
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    if device.type == "cpu":
        torch.set_num_threads(min(4, torch.get_num_threads()))
    seed_everything(config["seed"])
    data_dir = Path(data_dir or ROOT / "data/processed/un_pc_en_ar")
    release_path = data_dir / "release_manifest.json"
    release = json.loads(release_path.read_text())
    tokenizer_path = data_dir / "tokenizer/shared_bpe.model"
    identities = {"release_manifest_sha256": sha256_file(release_path),
                  "tokenizer_sha256": sha256_file(tokenizer_path),
                  "model_implementation_sha256": sha256_file(ROOT / "src/models/transformer.py"),
                  "data_reader_sha256": sha256_file(ROOT / "src/data/dataset.py")}
    if release["status"] != "ready" or identities["tokenizer_sha256"] != release["tokenizer_model_sha256"]:
        raise ValueError("An unchanged validated data release and tokenizer are required")
    if (config["model"]["src_vocab_size"] != release["vocab_size"]
            or config["model"]["trg_vocab_size"] != release["vocab_size"]
            or config["model"]["src_pad_idx"] != release["special_ids"]["pad"]
            or config["model"]["trg_pad_idx"] != release["special_ids"]["pad"]):
        raise ValueError("Model vocabulary and PAD settings must match the release")
    if fresh:
        model, previous = Transformer(**config["model"]).to(device), {}
    else:
        model, previous = load_model_checkpoint(resume or init_checkpoint, device)
        for key in ("release_manifest_sha256", "tokenizer_sha256"):
            if previous.get(key) != identities[key]:
                raise ValueError(f"Checkpoint identity mismatch: {key}")
        if previous["model_config"] != config["model"]:
            raise ValueError("Model configuration differs from the selected checkpoint")
    optimizer = torch.optim.AdamW(model.parameters(), lr=config["peak_learning_rate"],
                                  betas=(0.9, 0.98), eps=1e-9, weight_decay=config["weight_decay"])
    if not fresh:
        optimizer.load_state_dict(previous["optimizer_state_dict"])
    for group in optimizer.param_groups:
        group.update(lr=config["peak_learning_rate"], initial_lr=config["peak_learning_rate"],
                     weight_decay=config["weight_decay"])
    scheduler = make_scheduler(optimizer, config["warmup_steps"])
    scaler = torch.amp.GradScaler("cuda", enabled=config["use_amp"] and device.type == "cuda")
    state = {"step": 0, "epoch": 0, "batches_seen": 0, "best_val_loss": float("inf"),
             "best_checkpoint": None}
    history, validation_history = [], []
    if resume:
        if previous.get("training_state_version") not in (1, 2):
            raise ValueError("This checkpoint only supports warm start, not stateful resume")
        if previous["training_state_version"] == 2:
            if previous.get("training_engine_sha256") != sha256_file(ROOT / "src/training/engine.py"):
                raise ValueError("Training engine changed since checkpoint")
            if previous.get("training_runner_sha256") != sha256_file(Path(__file__)):
                raise ValueError("Training runner changed since checkpoint")
        if previous["config_signature"] != config_signature(config):
            raise ValueError("Resume training configuration differs from checkpoint")
        if previous["model_implementation_sha256"] != identities["model_implementation_sha256"]:
            raise ValueError("Model implementation changed since checkpoint")
        if previous["data_reader_sha256"] != identities["data_reader_sha256"]:
            raise ValueError("Data reader changed since checkpoint")
        if previous["device_type"] != device.type:
            raise ValueError("Stateful resume requires the same device type")
        optimizer.load_state_dict(previous["optimizer_state_dict"])
        scheduler.load_state_dict(previous["scheduler_state_dict"])
        scaler.load_state_dict(previous["scaler_state_dict"])
        state = dict(previous["training_state"])
        history, validation_history = list(previous["history"]), list(previous["validation_history"])
    if config["max_steps"] <= state["step"]:
        raise ValueError("max_steps must exceed the completed checkpoint step")
    folder = Path(output_dir)
    folder.mkdir(parents=True, exist_ok=False)
    write_json(folder / "config.json", config)
    train_data = EncodedTranslationDataset(data_dir, "train", seed=config["seed"])
    val_data = EncodedTranslationDataset(data_dir, "validation", shuffle=False)
    val_loader = DataLoader(val_data, batch_size=config["batch_size"], collate_fn=collate_translation,
                            num_workers=0, generator=torch.Generator().manual_seed(config["seed"]))
    val_batches = list(islice(val_loader, config["validation_batches"]))
    if not val_batches:
        raise ValueError("No validation batches")
    baseline = evaluate_batches(model, val_batches, device, max_batches=len(val_batches))
    print(f"Initial validation NLL: {baseline['loss']:.4f} on {sum(len(b['pair_ids']) for b in val_batches)} pairs", flush=True)
    if resume:
        restore_rng(previous["rng_state"])
    del previous
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    last_checkpoint = None
    stop_reason = "max_steps"
    initial_step = state["step"]
    initial_history_length = len(history)
    engine_hash = sha256_file(ROOT / "src/training/engine.py")
    runner_hash = sha256_file(Path(__file__))

    def after_step(record):
        nonlocal last_checkpoint, stop_reason
        state["step"] = record["step"]
        history.append(record)
        timed_out = time.perf_counter() - started >= config["max_wall_seconds"]
        final_step = record["step"] >= config["max_steps"] or timed_out
        if record["step"] % config["validate_every"] == 0 or final_step:
            metrics = evaluate_batches(model, val_batches, device, max_batches=len(val_batches))
            validation_history.append({"step": record["step"], **metrics})
            checkpoint = folder / f"step_{record['step']:07d}.pt"
            if metrics["loss"] < state["best_val_loss"]:
                state["best_val_loss"] = metrics["loss"]
                state["best_checkpoint"] = str(checkpoint.resolve())
            save_checkpoint(checkpoint, model, config["model"], optimizer,
                            completed_steps=state["step"], smoke_only=False, training_state_version=2,
                            training_engine_sha256=engine_hash, training_runner_sha256=runner_hash,
                            training_state=dict(state), experiment_config=config,
                            config_signature=config_signature(config), device_type=device.type,
                            scheduler_state_dict=scheduler.state_dict(), scaler_state_dict=scaler.state_dict(),
                            rng_state=capture_rng(device.type == "cuda"), history=history, validation_history=validation_history,
                            **identities)
            last_checkpoint = str(checkpoint.resolve())
            write_json(folder / "progress.json", {"state": state, "validation": validation_history,
                       "last_training_step": record, "last_checkpoint": last_checkpoint,
                       "elapsed_seconds": time.perf_counter() - started})
            print(f"Checkpoint {state['step']}: validation NLL={metrics['loss']:.4f}, token accuracy={metrics['token_accuracy']:.2%}", flush=True)
            model.train()
        if timed_out:
            stop_reason = "wall_time_limit"
            return False
        return True

    try:
        train_batches(model, training_batches(train_data, config["batch_size"], state, config["seed"]),
                      optimizer, device, max_steps=config["max_steps"] - state["step"],
                      label_smoothing=config["label_smoothing"], max_grad_norm=config["max_grad_norm"],
                      use_amp=config["use_amp"], scaler=scaler, scheduler=scheduler,
                      start_step=state["step"], on_step=after_step, log_every=config["log_every"],
                      accumulation_steps=config.get("accumulation_steps", 1))
    except BaseException as error:
        write_json(folder / "failure.json", {"status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                   "error": str(error), "last_complete_checkpoint": last_checkpoint})
        raise
    final_validation = evaluate_batches(model, val_batches, device, max_batches=len(val_batches))
    elapsed = time.perf_counter() - started
    new_tokens = sum(item["tokens"] for item in history[initial_history_length:])
    report = {"status": "completed" if state["step"] == config["max_steps"] else "time_limited",
              "stop_reason": stop_reason, "completed_steps": state["step"],
              "new_updates": state["step"] - initial_step,
              "training_examples_seen": sum(item["examples"] for item in history),
              "initial_checkpoint": None if fresh else str(Path(resume or init_checkpoint).resolve()),
              "mode": "fresh" if fresh else ("stateful_resume" if resume else "warm_start_with_optimizer_moments"),
              "accumulation_steps": config.get("accumulation_steps", 1),
              "nominal_effective_batch_size": config["batch_size"] * config.get("accumulation_steps", 1),
              "new_target_tokens": new_tokens,
              "end_to_end_target_tokens_per_second": new_tokens / elapsed,
              "config": config, "initial_validation": baseline, "final_validation": final_validation,
              "validation_pairs": sum(len(b["pair_ids"]) for b in val_batches),
              "history": history, "validation_history": validation_history,
              "state": state, "last_checkpoint": last_checkpoint,
              "elapsed_seconds": elapsed,
              "cuda_peak_allocated_mb": torch.cuda.max_memory_allocated(device) / 1024**2 if device.type == "cuda" else 0,
              "cuda_peak_reserved_mb": torch.cuda.max_memory_reserved(device) / 1024**2 if device.type == "cuda" else 0,
              "training_engine_sha256": engine_hash, "training_runner_sha256": runner_hash,
              "device": str(device), "torch_version": str(torch.__version__), **identities,
              "limitations": ["Step/time bounded run; inspect epoch and exposure counts", "Fixed validation subset, no test data",
                              "Training loss includes label smoothing; validation is unsmoothed NLL",
                              "Warm start is not exact resume; accumulation changes the effective batch",
                              "Throughput includes startup, I/O, validation and saving; not kernel-only speed"]}
    write_json(folder / "report.json", report)
    print(f"{report['status']}: {state['step']} steps; validation {baseline['loss']:.4f} -> {final_validation['loss']:.4f}", flush=True)
    return report
