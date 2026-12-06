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
    origin.add_argument("--init-checkpoint", type=Path)
    origin.add_argument("--resume", type=Path)
    parser.add_argument("--steps", type=int, help="Target total steps in this real-data run, excluding smoke steps")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    if args.steps is not None:
        config["max_steps"] = args.steps
    folder = args.output_dir or ROOT / "checkpoints" / (
        "training_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    report = run_training(config, folder, init_checkpoint=args.init_checkpoint,
                          resume=args.resume, device=args.device)
    print("Report:", folder / "report.json")
    print("Last checkpoint:", report["last_checkpoint"])
    print("Best checkpoint:", report["state"]["best_checkpoint"])


if __name__ == "__main__":
    main()
