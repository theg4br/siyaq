#!/usr/bin/env python3
"""Evaluate a checkpoint on validation or explicitly selected test data."""

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import torch
from data.common import write_json
from evaluation.reporting import evaluate_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--split", choices=("validation", "test"), default="validation")
    parser.add_argument("--batch-size", type=int, default=8)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--max-batches", type=int, default=16)
    scope.add_argument("--full-split", action="store_true")
    parser.add_argument("--generate-examples", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    folder = args.output_dir or ROOT / "logs" / ("evaluation_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    folder.mkdir(parents=True, exist_ok=False)
    try:
        report = evaluate_checkpoint(args.checkpoint, args.data_dir,
                                     device=args.device or ("cuda" if torch.cuda.is_available() else "cpu"),
                                     split=args.split, batch_size=args.batch_size,
                                     max_batches=None if args.full_split else args.max_batches,
                                     generate_examples=args.generate_examples, max_new_tokens=args.max_new_tokens)
        write_json(folder / "report.json", report)
    except BaseException as error:
        write_json(folder / "failure.json", {"error": str(error)})
        raise
    print("Report:", folder / "report.json")
    print("Evaluated pairs:", report["evaluated_pairs"], "full split:", report["full_split"])
    print("Unsmoothed token NLL:", report["metrics"]["loss"])


if __name__ == "__main__":
    main()
