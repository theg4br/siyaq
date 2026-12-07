#!/usr/bin/env python3
"""Continue on varied training pairs with explicit step and wall-time bounds."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.continuation import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    origin = parser.add_mutually_exclusive_group(required=True)
    origin.add_argument("--fresh", action="store_true", help="Random initialization; no smoke checkpoint required")
    origin.add_argument("--init-checkpoint", type=Path)
    origin.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Target total steps in this real-data run, excluding smoke steps")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--batch-size", type=int, help="Examples per microbatch, not per optimizer update")
    parser.add_argument("--accumulation-steps", type=int, help="Microbatches per token-weighted optimizer update")
    parser.add_argument("--max-wall-seconds", type=int, help="Soft wall-time budget")
    parser.add_argument("--validate-every", type=int, help="Validation/checkpoint interval in optimizer updates")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.steps is not None:
        config["max_steps"] = args.steps
    for key in ("batch_size", "accumulation_steps", "max_wall_seconds", "validate_every"):
        if getattr(args, key) is not None:
            config[key] = getattr(args, key)
    folder = args.output_dir or ROOT / "checkpoints" / (
        "training_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    report = run_training(config, folder, init_checkpoint=args.init_checkpoint,
                          resume=args.resume, fresh=args.fresh, data_dir=args.data_dir, device=args.device)
    print("Report:", folder / "report.json")
    print("Last checkpoint:", report["last_checkpoint"])
    print("Best checkpoint:", report["state"]["best_checkpoint"])


if __name__ == "__main__":
    main()
