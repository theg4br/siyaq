"""Token-normalized training steps with explicit resource and step bounds."""

from __future__ import annotations

import math
import random

import torch
from torch.nn import functional as F


def seed_everything(seed: int):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def to_device(batch, device):
    return {key: value.to(device) if isinstance(value, torch.Tensor) else value
            for key, value in batch.items()}


def loss_and_accuracy(logits, labels, pad_id=0, label_smoothing=0.0):
    tokens = labels.ne(pad_id).sum()
    if not tokens.item():
        raise ValueError("A training batch must contain non-padding labels")
    loss_sum = F.cross_entropy(logits.reshape(-1, logits.size(-1)), labels.reshape(-1),
                              ignore_index=pad_id, reduction="sum", label_smoothing=label_smoothing)
    correct = (logits.argmax(-1).eq(labels) & labels.ne(pad_id)).sum()
    return loss_sum / tokens, int(tokens.item()), int(correct.item())


@torch.inference_mode()
def evaluate_batches(model, batches, device, *, max_batches=1, pad_id=0, label_smoothing=0.0):
    if max_batches < 1:
        raise ValueError("max_batches must be positive")
    model.eval()
    total_loss, total_tokens, total_correct, count = 0.0, 0, 0, 0
    for batch in batches:
        batch = to_device(batch, device)
        loss, tokens, correct = loss_and_accuracy(
            model(batch["src_input"], batch["tgt_input"]), batch["tgt_output"], pad_id, label_smoothing)
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite evaluation loss")
        total_loss += float(loss) * tokens
        total_tokens += tokens
        total_correct += correct
        count += 1
        if count >= max_batches:
            break
    if not count:
        raise ValueError("No evaluation batches")
    return {"loss": total_loss / total_tokens, "token_accuracy": total_correct / total_tokens,
            "tokens": total_tokens, "batches": count}


def train_batches(model, batches, optimizer, device, *, max_steps, pad_id=0,
                  label_smoothing=0.1, max_grad_norm=1.0, use_amp=True,
                  scaler=None, scheduler=None, start_step=0, on_step=None, log_every=5):
    """Consume at most max_steps; an exhausted finite loader ends the run early."""
    if max_steps < 1 or not math.isfinite(max_grad_norm) or max_grad_norm <= 0:
        raise ValueError("Positive finite training bounds are required")
    amp_enabled = bool(use_amp and device.type == "cuda")
    if start_step < 0 or log_every < 1:
        raise ValueError("Invalid starting step or logging interval")
    if scaler is None:
        scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)
    history = []
    model.train()
    for local_step, batch in enumerate(batches, 1):
        step = start_step + local_step
        batch = to_device(batch, device)
        for amp_retries in range(4):
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
                logits = model(batch["src_input"], batch["tgt_input"])
                loss, tokens, correct = loss_and_accuracy(logits, batch["tgt_output"], pad_id, label_smoothing)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            try:
                grad_norm = torch.nn.utils.clip_grad_norm_(
                    model.parameters(), max_grad_norm, error_if_nonfinite=True)
            except RuntimeError:
                nonfinite = any(parameter.grad is not None and not torch.isfinite(parameter.grad).all()
                                for parameter in model.parameters())
                if not amp_enabled or not scaler.is_enabled() or not nonfinite or amp_retries == 3:
                    optimizer.zero_grad(set_to_none=True)
                    raise
                # unscale_ has recorded the overflow. Reduce the scale without
                # updating weights, the scheduler, the stream position or step.
                old_scale = scaler.get_scale()
                scaler.update()
                print(f"AMP overflow at step {step}; retrying the same batch "
                      f"with scale {old_scale:g} -> {scaler.get_scale():g}", flush=True)
                continue
            break
        learning_rate = optimizer.param_groups[0]["lr"]
        scaler.step(optimizer)
        scaler.update()
        if scheduler is not None:
            scheduler.step()
        history.append({"step": step, "loss": float(loss.detach()), "tokens": tokens,
                        "token_accuracy": correct / tokens, "grad_norm": float(grad_norm),
                        "learning_rate": learning_rate, "examples": batch["src_input"].size(0),
                        "amp_retries": amp_retries})
        if local_step == 1 or step % log_every == 0 or local_step == max_steps:
            print(f"Step {step}/{start_step + max_steps}: loss={history[-1]['loss']:.4f}, grad_norm={float(grad_norm):.4f}", flush=True)
        if on_step is not None and on_step(history[-1]) is False:
            break
        if local_step >= max_steps:
            break
    if not history:
        raise ValueError("No training batches")
    return history
