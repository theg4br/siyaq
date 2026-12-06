#!/usr/bin/env python3
"""Run the browser-facing app without importing PyTorch or loading a model."""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import uvicorn
from webapp.app import create_app


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--model-port", type=int, default=8766)
    args = parser.parse_args()
    if not all(1 <= port <= 65535 for port in (args.port, args.model_port)) or args.port == args.model_port:
        parser.error("app and model ports must be distinct integers between 1 and 65535")
    print(f"Model backend: http://127.0.0.1:{args.model_port}; UI: /docs", flush=True)
    uvicorn.run(create_app(f"http://127.0.0.1:{args.model_port}"),
                host="127.0.0.1", port=args.port, access_log=False, workers=1)


if __name__ == "__main__":
    main()
