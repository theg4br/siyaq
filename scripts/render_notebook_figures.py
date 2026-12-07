#!/usr/bin/env python3
"""Render the notebook schematics locally; no network, model weights or data jobs."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "notebooks"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from _support import (attention_mechanics, data_resource_flow, process_flow,
                      residual_path, style_plots, transformer_overview)


def main():
    style_plots()
    folder = ROOT / "notebooks/assets"
    folder.mkdir(parents=True, exist_ok=True)
    figures = [("transformer-overview", transformer_overview()),
               ("project-flow", process_flow("project")),
               ("inference-flow", process_flow("inference")),
               ("post-norm-residual", residual_path()),
               ("attention-mechanics", attention_mechanics()),
               ("data-resource-flow", data_resource_flow())]
    for name, figure in figures:
        for extension in ("svg", "png"):
            path = folder / f"{name}.{extension}"
            figure.savefig(path, bbox_inches="tight",
                           metadata={"Date": None} if extension == "svg" else None)
            if extension == "svg":
                path.write_text("\n".join(line.rstrip() for line in path.read_text().splitlines()) + "\n")
        plt.close(figure)
        print("Rendered", name)


if __name__ == "__main__":
    main()
