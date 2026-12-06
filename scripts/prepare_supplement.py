#!/usr/bin/env python3
"""Validate authored pairs and prepare a separate mixed-adaptation data release."""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.supplemental import prepare_supplement


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=ROOT / "data/supplemental/general_en_ar")
    parser.add_argument("--un-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "data/processed/general_support_en_ar")
    parser.add_argument("--consumed-prefix", type=int, default=240000)
    parser.add_argument("--rehearsal-pairs", type=int, default=4096)
    args = parser.parse_args()
    report = prepare_supplement(args.source_dir, args.un_dir, args.output_dir,
                                consumed_prefix=args.consumed_prefix, rehearsal_pairs=args.rehearsal_pairs)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
