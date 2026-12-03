#!/usr/bin/env python3
"""Prepare the full pinned UN corpus without saving raw shards locally."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.common import load_config
from data.pipeline import deduplicate_and_split, stream_clean


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=("clean", "split", "all"), default="all")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage in ("clean", "all"):
        stream_clean(config)
    if args.stage in ("split", "all"):
        print(deduplicate_and_split(config)["split_counts"])


if __name__ == "__main__":
    main()
