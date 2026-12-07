#!/usr/bin/env python3
"""Measure one bounded fresh-training pilot; never change an existing model."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.common import write_json
from training.continuation import run_training


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/training.json")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--steps", type=int, default=20, help="1..100 measured optimizer updates")
    parser.add_argument("--max-wall-seconds", type=int, default=120, help="1..600 soft seconds")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100 or not 1 <= args.max_wall_seconds <= 600:
        parser.error("Pilot bounds are 1..100 updates and 1..600 soft seconds")
    config = json.loads(args.config.read_text())
    config.update(batch_size=args.batch_size, accumulation_steps=args.accumulation_steps,
                  max_steps=args.steps, max_wall_seconds=args.max_wall_seconds,
                  validation_batches=1, validate_every=args.steps, log_every=max(1, args.steps // 4))
    folder = args.output_dir or ROOT / "checkpoints" / ("pilot_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    report = run_training(config, folder, fresh=True, data_dir=args.data_dir, device=args.device)
    summary = {key: report[key] for key in ("completed_steps", "new_target_tokens",
               "end_to_end_target_tokens_per_second", "elapsed_seconds", "nominal_effective_batch_size",
               "cuda_peak_allocated_mb", "cuda_peak_reserved_mb", "device", "status")}
    summary["purpose"] = "Resource pilot with random initialization, not a quality result"
    summary["timing_scope"] = "Includes initialization, data reads/checksums, validation and final checkpoint; no warmup exclusion"
    summary["comparison_rule"] = "Use the same data, seed and effective example budget; examples/tokens may differ at epoch tails"
    write_json(folder / "benchmark.json", summary)
    print(json.dumps(summary, indent=2))
    print("Pilot artifacts:", folder)


if __name__ == "__main__":
    main()
