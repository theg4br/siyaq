"""Versioned local checkpoints; loading never executes arbitrary pickle globals."""

from pathlib import Path

import torch

from models import Transformer


def save_checkpoint(path, model, model_config, optimizer, **metadata):
    path = Path(path)
    if path.exists():
        raise FileExistsError(f"Refusing to overwrite checkpoint: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = {"format_version": 1, "model_config": model_config,
                  "model_state_dict": model.state_dict(),
                  "optimizer_state_dict": optimizer.state_dict(), **metadata}
    temporary = path.with_suffix(path.suffix + ".partial")
    torch.save(checkpoint, temporary)
    temporary.replace(path)


def load_model_checkpoint(path, device="cpu"):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint.get("format_version") != 1:
        raise ValueError("Unsupported checkpoint format; legacy notebook checkpoints are not auto-resumed")
    model = Transformer(**checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    return model.to(device), checkpoint
