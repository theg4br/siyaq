#!/usr/bin/env python3
"""Extract original figures from the pinned arXiv v7 PDF using Poppler."""

import argparse
import hashlib
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PDF_SHA256 = "bdfaa68d8984f0dc02beaca527b76f207d99b666d31d1da728ee0728182df697"
# Pixel crops at 180 dpi; include the original figure captions.
FIGURES = [(3, (440, 160, 680, 900), "figure-1-transformer"),
           (4, (260, 160, 1010, 600), "figure-2-attention")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "notebooks/assets/paper")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    if hashlib.sha256(args.pdf.read_bytes()).hexdigest() != PDF_SHA256:
        parser.error("PDF differs from the inspected arXiv v7 file; do not reuse unverified crop coordinates")
    renderer = shutil.which("pdftoppm")
    if renderer is None:
        parser.error("Install Poppler's pdftoppm outside the project environment")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for _, _, name in FIGURES:
        if (args.output_dir / f"{name}.png").exists() and not args.overwrite:
            parser.error("Output already exists; use a new directory or explicit --overwrite")
    for page, (x, y, width, height), name in FIGURES:
        prefix = args.output_dir / name
        subprocess.run([renderer, "-f", str(page), "-l", str(page), "-r", "180",
                        "-x", str(x), "-y", str(y), "-W", str(width), "-H", str(height),
                        "-singlefile", "-png", str(args.pdf), str(prefix)], check=True)
        print(prefix.with_suffix(".png"))


if __name__ == "__main__":
    main()
