"""Model-owning inference service, loaded only by the model worker process."""

import json
from pathlib import Path

import sentencepiece as spm
import torch

from data.cleaning import normalize_text
from data.common import sha256_file
from training.checkpoints import load_model_checkpoint
from .decoding import greedy_decode

WARNING = "Experimental checkpoint; translation quality is not established."


class TranslationService:
    def __init__(self, checkpoint, data_dir, device=None):
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        data_dir = Path(data_dir)
        release_path = data_dir / "release_manifest.json"
        tokenizer_path = data_dir / "tokenizer/shared_bpe.model"
        release = json.loads(release_path.read_text())
        self.model, metadata = load_model_checkpoint(checkpoint, self.device)
        if (release["status"] != "ready"
                or metadata.get("tokenizer_sha256") != sha256_file(tokenizer_path)
                or metadata.get("release_manifest_sha256") != sha256_file(release_path)):
            raise ValueError("Checkpoint, tokenizer and validated data release must match")
        self.model.eval()
        self.processor = spm.SentencePieceProcessor(model_file=str(tokenizer_path))
        self.max_length = self.model.max_length
        self.info = {"project": "SIYAQ", "checkpoint": Path(checkpoint).name,
                     "checkpoint_sha256": sha256_file(Path(checkpoint)),
                     "completed_steps": metadata.get("completed_steps"),
                     "device": str(self.device), "source_language": "en", "target_language": "ar",
                     "max_input_tokens": self.max_length, "max_new_tokens": min(128, self.max_length - 1),
                     "decoding": "greedy", "warning": WARNING}

    def translate(self, text, max_new_tokens):
        text = normalize_text(text)
        if not text:
            raise ValueError("Input must not be empty after normalization")
        ids = self.processor.encode(text, add_bos=True, add_eos=True)
        if len(ids) > self.max_length:
            raise ValueError(f"Input exceeds {self.max_length} tokens including BOS/EOS; not truncated")
        generated = greedy_decode(self.model, torch.tensor([ids], device=self.device),
                                  max_new_tokens=max_new_tokens)[0].tolist()
        tokens = [token for token in generated if token not in (0, 2, 3)]
        return {"translation": self.processor.decode(tokens), "source_language": "en",
                "target_language": "ar", "input_tokens": len(ids),
                "generated_tokens": len(generated) - 1, "limit_reached": 3 not in generated,
                "checkpoint_steps": self.info["completed_steps"], "warning": WARNING}
