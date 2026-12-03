#!/usr/bin/env python3
"""Validate every local cleaned/encoded artifact and publish release readiness."""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.common import load_config
from data.validation import validate_release


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    args = parser.parse_args()
    report = validate_release(load_config(args.config))
    print(f"{report['status']}: {len(report['checks'])} checks")
