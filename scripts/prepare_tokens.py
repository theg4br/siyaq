#!/usr/bin/env python3
"""Fit train-only BPE, then encode the clean local corpus."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.common import load_config
from data.tokenization import encode_split, train_tokenizer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--stage", choices=("tokenizer", "encode", "all"), default="all")
    args = parser.parse_args()
    config = load_config(args.config)
    if args.stage in ("tokenizer", "all"):
        print(train_tokenizer(config))
    if args.stage in ("encode", "all"):
        for split in ("validation", "test", "train"):
            encode_split(config, split)


if __name__ == "__main__":
    main()
