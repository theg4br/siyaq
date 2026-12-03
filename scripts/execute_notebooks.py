#!/usr/bin/env python3
"""Execute the audit notebooks with the project-local Python kernel."""

import argparse
import sys
from pathlib import Path

import nbformat
from ipykernel.kernelspec import install
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("notebooks", nargs="*", type=Path)
    args = parser.parse_args()
    if Path(sys.prefix) != ROOT / ".venv":
        raise RuntimeError("Activate the project .venv before executing notebooks.")
    install(prefix=sys.prefix, kernel_name="siyaq", display_name="SIYAQ (Python 3.12)")
    paths = args.notebooks or sorted((ROOT / "notebooks").glob("*.ipynb"))
    for path in paths:
        notebook = nbformat.read(path, as_version=4)
        nbformat.validate(notebook)
        client = NotebookClient(notebook, timeout=600, kernel_name="siyaq",
                                resources={"metadata": {"path": str(ROOT)}}, record_timing=True)
        print(f"Executing {path}", flush=True)
        client.execute()
        nbformat.validate(notebook)
        nbformat.write(notebook, path)
        print(f"Saved executed notebook: {path}", flush=True)


if __name__ == "__main__":
    main()
