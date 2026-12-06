#!/usr/bin/env python3
"""Greedy English-to-Arabic inference with a versioned local checkpoint."""

import argparse
import json
import sys
from pathlib import Path

import sentencepiece as spm
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.cleaning import normalize_text
from data.common import sha256_file
from evaluation.decoding import greedy_decode
from training.checkpoints import load_model_checkpoint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--text", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data/processed/un_pc_en_ar")
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer_path = args.data_dir / "tokenizer/shared_bpe.model"
    release_path = args.data_dir / "release_manifest.json"
    release = json.loads(release_path.read_text())
    model, metadata = load_model_checkpoint(args.checkpoint, device)
    if (release["status"] != "ready"
            or metadata.get("tokenizer_sha256") != sha256_file(tokenizer_path)
            or metadata.get("release_manifest_sha256") != sha256_file(release_path)):
        raise ValueError("Checkpoint, tokenizer and validated data release must match")
    text = normalize_text(args.text)
    if not text:
        raise ValueError("Input must not be empty after normalization")
    processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
    ids = processor.encode(text, add_bos=True, add_eos=True)
    if len(ids) > model.max_length:
        raise ValueError("Input exceeds model capacity; it was not silently truncated")
    generated = greedy_decode(model, torch.tensor([ids], device=device), max_new_tokens=args.max_new_tokens)
    tokens = [token for token in generated[0].tolist() if token not in (0, 2, 3)]
    if metadata.get("smoke_only"):
        print("WARNING: tiny-batch diagnostic checkpoint; not a trained general translator.", file=sys.stderr)
    print(processor.decode(tokens))


if __name__ == "__main__":
    main()
