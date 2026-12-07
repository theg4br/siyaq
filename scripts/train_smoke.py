#!/usr/bin/env python3
"""Run a tiny bounded experiment; never copy datasets or resume old weights."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from training.smoke import run_smoke


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "configs/smoke_training.json")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    args = parser.parse_args()
    folder = args.output_dir or ROOT / "checkpoints" / ("smoke_" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ"))
    report = run_smoke(json.loads(args.config.read_text()), folder, data_dir=args.data_dir, device=args.device)
    print("Report:", folder / "report.json")
    print("Checkpoint:", report["checkpoint"])


if __name__ == "__main__":
    main()
