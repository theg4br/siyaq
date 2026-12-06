#!/usr/bin/env python3
"""Run a separate bounded 50/50 synthetic and UN adaptation experiment."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.adaptation import run_adaptation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "data/processed/general_support_en_ar")
    parser.add_argument("--un-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--max-wall-seconds", type=int, default=900)
    parser.add_argument("--learning-rate", type=float, default=0.0002)
    parser.add_argument("--validate-every", type=int, default=250)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    output = args.output_dir or ROOT / "checkpoints" / (
        "adaptation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    report = run_adaptation(args.checkpoint, args.prepared_dir, output, un_dir=args.un_dir,
                            steps=args.steps, max_wall_seconds=args.max_wall_seconds,
                            learning_rate=args.learning_rate, validate_every=args.validate_every, device=args.device)
    print("Report:", output / "report.json")
    print("Selected checkpoint:", report["selected_checkpoint"])


if __name__ == "__main__":
    main()
