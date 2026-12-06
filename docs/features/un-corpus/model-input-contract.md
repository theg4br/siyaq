# Model input contract

These data adapters do not implement attention, optimization or training loops.
They prepare batches for the model. The current custom Transformer and bounded
training experiment are described in `docs/phases/model-development/overview.md`.

## Tokenizer and release

Shared SentencePiece BPE, 32,000 tokens, fits 250,000 deterministically sampled
**training pairs** (500,000 text lines). The complete clean training split,
including pairs not used for learning BPE, is encoded afterwards. Validation and
test are encoded with the same frozen tokenizer and never influence its fit.
Saved training pair IDs make this boundary auditable.

Explicit cleaning performs normalization; SentencePiece normalization is
`identity`. UTF-8 byte fallback supports unseen Unicode characters without
unknown-token substitution. Every encoded pair is round-tripped to verify
exact reconstruction of both cleaned strings. Failures go to quarantine.

Special IDs are `PAD=0`, `UNK=1`, `BOS=2`, `EOS=3`. Both source and target store
`[BOS] + text_ids + [EOS]`. The 256-token maximum **includes** BOS/EOS. A pair
exceeding the limit on either side is quarantined, not truncated. Variable-length
integer lists are stored in Parquet; no dataset-wide padding is saved.

## PyTorch usage

From the project root, after the release passes `scripts/validate_data.py`:

```python
import sys
from pathlib import Path
from torch.utils.data import DataLoader

sys.path.insert(0, str(Path.cwd() / "src"))
from data.dataset import EncodedTranslationDataset, collate_translation

dataset = EncodedTranslationDataset("data/processed/un_pc_en_ar", split="train")
loader = DataLoader(dataset, batch_size=16, collate_fn=collate_translation,
                    num_workers=0, pin_memory=False)
batch = next(iter(loader))
```

Start with `num_workers=0` on this machine to keep memory bounded. The batch size
above is an input demonstration, not a measured fit guarantee for your model.
For later epochs call `dataset.set_epoch(epoch)` before constructing/iterating
the loader. With worker processes, use `persistent_workers=False` so that the new
epoch state is copied to them. When using workers, set
`multiprocessing_context="spawn"` to avoid forking an already threaded Python
process. Workers receive disjoint shards.

The current reader retains bounded length-bucket shuffling from the dataset
refactor: it sorts each buffer by maximum pair length, shuffles examples within
64-example buckets and shuffles the bucket order. All workers first partition
the same file permutation; worker-specific randomness is applied only after
that partition. This prevents overlapping or omitted shards when training
shuffle and multiple workers are both enabled. This is not DDP rank sharding.
Corrupted-shard checksum failures raise `ValueError`.

| Batch field | Shape / meaning |
|---|---|
| `src_input` | `[B,S]` int64, dynamically padded English IDs |
| `tgt_input` | `[B,T]` int64, target without final EOS |
| `tgt_output` | `[B,T]` int64, target without initial BOS |
| `src_key_padding_mask` | `[B,S]` bool; True blocks a padded source key |
| `tgt_key_padding_mask` | `[B,T]` bool; True blocks a padded target key |
| `tgt_causal_mask` | `[T,T]` bool; True blocks future target positions |
| `ntokens` | Number of non-padding target labels, including EOS |
| `pair_ids` | Stable provenance keys, one per example |

**Mask polarity is True = blocked.** Expand padding masks over heads and query
positions inside your attention implementation. If it expects True = allowed,
invert these masks explicitly. Use `ignore_index=0` for a token loss. The collator
does not move data to CUDA or apply attention and does not pad to 256 blindly.

For inference, normalize English with `data.cleaning.normalize_text`, encode
using `tokenizer/shared_bpe.model` with BOS/EOS, and start decoder generation
with BOS. Stop at EOS, remove control/padding IDs and decode with the same model.
Never fit a new tokenizer for inference.

## Reproduction

```bash
python scripts/prepare_data.py
python scripts/prepare_tokens.py
python scripts/validate_data.py
python -m unittest discover -s tests -v
```

Read `release_manifest.json` for actual accepted counts, the vocabulary, IDs,
source revision and validation-report hash. The loader requires a ready release
and verifies each shard's SHA-256 before reading it by default. A failed
validation run revokes the readiness marker.
Local data artifacts and tokenizer models are ignored by Git; scripts, policies,
tests, configuration and executed notebook evidence are committed.
