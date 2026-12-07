#!/usr/bin/env python3
"""Run model inference independently of the browser-facing application."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

import uvicorn
from app.worker import create_app
from evaluation.service import TranslationService


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("port must be between 1 and 65535")
    service = TranslationService(args.checkpoint, args.data_dir, args.device)
    print("WARNING: experimental model worker; translation quality is not established.", flush=True)
    uvicorn.run(create_app(service), host="127.0.0.1", port=args.port, access_log=False, workers=1)


if __name__ == "__main__":
    main()
