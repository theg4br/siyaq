#!/usr/bin/env python3
"""Serve a selected local checkpoint for development testing only."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from aiohttp import web
from evaluation.api import TranslationService, create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    service = TranslationService(args.checkpoint, args.data_dir, args.device)
    print("WARNING: local development API; not a production or quality-validated translator.", flush=True)
    web.run_app(create_app(service), host="127.0.0.1", port=args.port, access_log=None)


if __name__ == "__main__":
    main()
