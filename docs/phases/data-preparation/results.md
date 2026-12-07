# Completed data preparation release

Validated on 2026-12-03. Project root: `/home/gabr/General/siyaq`.
All documentation, code comments and notebook explanations are in English.
Arabic is retained only where it is actual translation data or a test fixture.

## Source and measured accounting

Source: `Helsinki-NLP/un_pc`, `ar-en`, English -> Arabic, revision
`99a0348ce711ec6b30d5f18d70c0d30c971011c7`.

| Stage | Pairs |
|---|---:|
| Streamed input, all 17 shards | 20,044,478 |
| Text-rule quarantine | 2,541,629 |
| Normalized text candidates | 17,502,849 |
| Unique normalized pairs | 15,025,491 |
| Unique English source sentences | 14,167,637 |
| Unique English sources and Arabic targets | 13,951,991 |
| Encoding quarantine: over 256 tokens on either side | 1,363 |
| Final encoded pairs | 13,950,628 |

| Split | Clean text pairs | Final encoded pairs |
|---|---:|---:|
| Train | 13,924,235 | 13,922,872 |
| Validation | 13,874 | 13,874 |
| Test | 13,882 | 13,882 |

No raw corpus file was saved locally; `data/raw/` is empty. The source was read
through bounded HTTPS memory buffers. The previous dataset and notebook were
removed from the project using the desktop Trash and remain recoverable there.

## Tokenizer and model inputs

- Shared SentencePiece BPE: 32,000 tokens, fitted on 250,000 deterministic
  training pairs only. Validation and test never participate in the fit.
- PAD=0, UNK=1, BOS=2, EOS=3; UTF-8 byte fallback; explicit upstream cleaning.
- Maximum 256 tokens includes BOS/EOS. No truncation or stored global padding.
- All encoded pairs passed exact decoding round-trip checks on both sides.
  Unknown-token and round-trip rejection counts were both zero.
- Parquet token parts: 140 train, one validation, one test.
- PyTorch dataset/collator provide bounded shuffling, dynamic padding,
  teacher-forcing targets and Boolean masks with True = blocked.

Read `docs/features/un-corpus/model-input-contract.md` before using the loader.
At that data-preparation milestone, no Transformer, attention layer, optimizer
or training loop had yet been implemented. Those were added in the later
[model-development phase](../model-development/overview.md).

## Delivered files

The original data-stage notebooks have since been consolidated into the current
executed walkthrough. Historical corpus measurements above are unchanged.

1. `notebooks/01_data_exploration.ipynb`: pinned source, full-corpus census,
   quality flags and an optional bounded local candidate sample.
2. `notebooks/02_data_preparation.ipynb`: preparation decisions, BPE, special
   IDs, tiny real CPU batches, teacher forcing and masks.
3. `notebooks/03_transformer.ipynb`: architecture, dimensions, causal checks and
   recorded training results; new training is opt in.
4. `notebooks/04_inference.ipynb`: generation, worker separation and recorded
   failures; live HTTP inference is opt in.

See [the current notebook guide](../../../notebooks/README.md) for prerequisites
and the distinction between historical evidence and demonstrations.

Reusable commands, from an activated project `.venv`:

```bash
python scripts/prepare_data.py
python scripts/prepare_tokens.py
python scripts/validate_data.py
python scripts/execute_notebooks.py
python -m unittest discover -s tests -v
```

Local outputs are in `data/processed/un_pc_en_ar/`:

| Path | Purpose |
|---|---|
| `clean/{train,validation,test}/` | Deduplicated normalized text and provenance |
| `encoded/{train,validation,test}/` | Variable-length integer sequences |
| `tokenizer/shared_bpe.model` | Frozen train-only tokenizer for training/inference |
| `tokenizer/training_pair_ids.parquet` | Auditable train-only sample membership |
| `quarantine/` | Normalized text rejected by text rules, with reasons |
| `encoding_quarantine/` | Pair IDs, lengths and reasons rejected during encoding |
| `candidates/`, `receipts/` | Normalized intermediates and resumable shard receipts |
| `work/` | Disk-backed deduplication database and spill workspace, not training inputs |
| `release_manifest.json` | Ready status, counts, settings and artifact identities |
| `validation_report.json` | All 537 full-release checks and runtime provenance |

Data, tokenizer artifacts and intermediate databases are excluded from Git.
Source, configuration, policies, tests and executed notebooks are committed
locally on `dev`. No remote repository, push or feature branch was created.

## Verification and environment

The complete release passed **537 checks** over all local clean/encoded rows,
artifact hashes, global uniqueness, holdout isolation, tokenizer sample
provenance, sequence boundaries/ranges and encoded-to-clean membership.
The readiness marker is revoked if subsequent validation fails. Shard hashes
are checked by the dataset reader by default. The regression suite passed
**21 tests**, including corrupt-artifact rejection and multiworker uniqueness.
`pip check` reported no broken requirements.

| Component | Verified version/status |
|---|---|
| Python | 3.12.15 |
| pip | 26.3 |
| Virtual environment | Project `.venv`, activated for dependency commands |
| PyTorch | 2.15.0+cu134 |
| CUDA runtime / availability | 13.4 / available |
| GPU | NVIDIA GeForce RTX 3060 Laptop GPU |
| GPU tensor allocation | Passed |
| PyArrow | 26.0.1 |
| DuckDB | 2.0.1 |
| fsspec / aiohttp | 2026.9.0 / 3.14.5 |
| SentencePiece | 0.2.3 |

Core direct dependencies are pinned in `requirements.txt`; notebook tooling
is pinned separately in `requirements-notebooks.txt`.

## Warnings and limits

Technical readiness is **not semantic certification**. The bilingual AI-assisted
inspection of 24 clustered diagnostic candidates found 20 broadly aligned
pairs, three incomplete/partial pairs and one mismatched detail. This is not a
representative corpus-wide error estimate. See the English notes in
`docs/features/un-corpus/semantic-review.json`. Do not interpret structural
acceptance as proof of correct translation.

The data is predominantly formal UN language. Content-disjoint holdouts are
custom project splits, not an official benchmark. Document-level isolation and
all semantic near-duplicate leakage cannot be guaranteed without document IDs.

Notebook execution also emitted the installed Jupyter kernel's warning about
unencrypted local TCP transport. Execution succeeded; no externally accessible
notebook server was started. Use a suitably secured interactive kernel setup
before exposing notebook services to other machines.

Validation report SHA-256:
`f279022393efc60c0a2f48e015d59f2bd2e25bd6e2083f2f122cad96860fd7d4`.
