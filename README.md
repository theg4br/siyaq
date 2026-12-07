# SIYAQ — the Transformer, built from scratch

An English-to-Arabic research implementation of *Attention Is All You Need* (Vaswani et al., 2017), using PyTorch tensor operations and basic layers. The project connects a memory-bounded parallel-text pipeline to explicit attention, an encoder–decoder, checkpointed training and autoregressive inference.

**Research deliverable: an implementation and learning project.** Its main deliverables are the paper walkthrough, reproducible data preparation and local training workflow. Follow-up resource tooling supports new experiments; the saved model is experimental and still produces poor translations, not a finished translation product.

## Read the implementation

![Original Figure 1 from Attention Is All You Need](notebooks/assets/paper/figure-1-transformer.png)

Figure 1 reproduced from Vaswani et al., [Attention Is All You Need](https://arxiv.org/pdf/1706.03762v7), page 3. [Attribution and extraction details](notebooks/assets/paper/README.md).

We implement its embedding/position inputs, attention blocks, Add & Norm, FFN and vocabulary projection explicitly. SIYAQ's configured model uses **three** encoder and decoder blocks, width **256**, eight heads and a shared 32,000-token BPE vocabulary. Embedding matrices and the output projection are separate. This is a smaller implementation of the paper's architecture, not a reproduction of Transformer Base or its benchmark results. The [paper-to-code map](docs/features/transformer/paper-to-code.md) identifies each original diagram block in our classes.

| Start here | What you will find |
| --- | --- |
| [Paper → implementation](docs/features/transformer/paper-to-code.md) | Equations, tensor shapes, component diagrams, code locations and deliberate differences from the paper |
| [Local training manual](docs/guides/local-training.md) | Environment setup, obtaining/loading data, smoke training, continuation, resume and inference |
| [Data pipeline engineering](docs/features/un-corpus/resource-efficient-pipeline.md) | How 20 million input pairs were processed without retaining a raw corpus or loading it all into RAM |
| [Documentation index](docs/README.md) | Current guides, contracts and historical experiment reports |

The primary interactive explanation is in actual Jupyter notebooks, with saved outputs:

| Order | Notebook | Focus |
| --- | --- | --- |
| 01 | [Data exploration](notebooks/01_data_exploration.ipynb) | Source choice, corpus census, cleaning decisions and limitations |
| 02 | [Data preparation](notebooks/02_data_preparation.ipynb) | BPE, token IDs, teacher forcing, padding and masks |
| 03 | [Transformer architecture](notebooks/03_transformer.ipynb) | Q/K/V, positions, attention, residuals, FFN, dimensions and training curves |
| 04 | [Inference](notebooks/04_inference.ipynb) | Checkpoint identity, greedy generation, separate API worker and actual failures |

Default notebook execution does not download data or start training. Notebook 02 needs the processed release; saved outputs can be read without it. See [notebook usage](notebooks/README.md). These guides supplement the notebooks rather than replacing them with Markdown copies.

## What “from scratch” means here

[`src/models/transformer.py`](src/models/transformer.py) implements scaled dot-product attention, head splitting/concatenation, sinusoidal positions, post-norm residual blocks, encoder self-attention, masked decoder self-attention and encoder–decoder cross-attention. It uses `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, dropout and tensor operations; it does not use `nn.Transformer`, `nn.MultiheadAttention`, pretrained weights or a translation service.

PyTorch supplies autograd, optimizers and GPU execution. SentencePiece supplies BPE; PyArrow, DuckDB and fsspec support data processing. “From scratch” describes the Transformer implementation, not a reimplementation of these libraries.

![Original Figure 2: scaled dot-product attention and multi-head attention](notebooks/assets/paper/figure-2-attention.png)

Figure 2 reproduced from Vaswani et al., [Attention Is All You Need](https://arxiv.org/pdf/1706.03762v7), page 4. The MatMul, Scale, Mask, SoftMax, head concatenation and Linear boxes correspond to operations in `SelfAttention.forward`.

Attention weights are computed from `QKᵀ / sqrt(d_head)`, with blocked positions masked before softmax. In cross-attention, the decoder supplies Q and encoder memory supplies K/V. The [architecture guide](docs/features/transformer/paper-to-code.md) follows these operations into the actual classes.

## Processing the corpus within a local resource budget

![Streaming data preparation and local storage boundaries](notebooks/assets/data-resource-flow.png)

The pinned UN Parallel Corpus release contained **20,044,478 pairs in 17 shards**. HTTPS range reads, bounded in-memory queues, batch processing, disk-backed global deduplication and sharded Parquet outputs made processing possible without a retained raw copy. Train-only BPE and variable-length token storage feed a streaming, dynamically padded PyTorch loader.

| Recorded stage | Pairs |
| --- | ---: |
| Remote input census | 20,044,478 |
| Accepted normalized candidates | 17,502,849 |
| After global pair/source/target deduplication | 13,951,991 |
| Encoded training split | 13,922,872 |
| Encoded validation / test | 13,874 / 13,882 |

The release passed 537 structural and artifact checks. This does not certify translation alignment or document-level holdout independence. No before/after speed benchmark was run: the engineering claim is bounded-memory processing and recoverability, not an unmeasured speedup. See [mechanisms, tradeoffs and evidence](docs/features/un-corpus/resource-efficient-pipeline.md).

## Computational resources and research limitations

The experiments were constrained by the available **RTX 3060 Laptop GPU (6 GiB VRAM), roughly 13 GiB system RAM and a limited training-time budget**. We used a 30,130,688-parameter model, batches of eight, CUDA mixed precision and short bounded runs. These constraints limited the scale of experiments; they are **not a proven sole cause** of poor translation quality.

The main UN run stopped at 50,000 updates: 400,000 example presentations, approximately **2.87% of one training epoch**. The selected step-49,800 checkpoint achieved full-validation NLL **6.1951** and teacher-forced token accuracy **20.02%** over 13,874 pairs. All seven reviewed basic diagnostic prompts still produced incorrect translations. Lower loss does not establish usable autoregressive translation. The separate 300-pair synthetic support experiment did not resolve the failures either.

The final 20,000-update session took about 14 minutes and peaked at about 1.55 GiB of allocated CUDA tensor memory. That is not total GPU/process memory or a full-corpus runtime estimate. It also shows that the configured model did not simply exhaust all 6 GiB of VRAM. Domain mismatch, optimization choices, source conditioning and broader translation evaluation remain unresolved. No corpus BLEU/chrF result or successful paper-quality reproduction is claimed.

The selected candidate was not deployed over the earlier development checkpoint. Historical service checks do not imply that a server is currently running. See the [measured training report](docs/phases/model-development/extended-training-results.md) and [closure record](docs/phases/project-organization/research-handoff.md).

## Run it on your machine

Use Python 3.12 with `venv` and `pip`. Check the official [PyTorch installation selector](https://pytorch.org/get-started/locally/) against your OS and driver before installing: the tracked dependency files record the original Linux CUDA environment and are not universal CPU/macOS lockfiles.

Follow the [local training manual](docs/guides/local-training.md) in order. It distinguishes a fresh preparation from reusing an existing checkpoint-bound release, then shows how to load a batch, create your own initial checkpoint and train without relying on this machine's untracked files. Datasets, tokenizer artifacts and checkpoints are not included in a Git checkout.

The [resource-aware training guide](docs/features/training/efficient-training.md) documents direct `--fresh` training, token-weighted gradient accumulation, wall-time/checkpoint controls, a bounded resource pilot and standalone evaluation. These tools do not imply a measured speedup or improved translation quality. Existing defaults remain accumulation=1; legacy stateful checkpoints remain supported under their original configuration.

## Repository map

```text
siyaq/
├── app/                     # FastAPI boundary; no research implementation
│   ├── gateway.py           # Model-free app factory and HTTP-client lifecycle
│   ├── worker.py            # Worker factory and inference-thread lifecycle
│   ├── contracts.py         # HTTP schemas, request bounds and shared defaults
│   ├── proxy.py             # App-to-worker HTTP forwarding
│   └── routes/              # Gateway and worker endpoints
├── configs/                 # Preparation, smoke and continuation settings
├── data/
│   ├── raw/                 # Empty; no retained source shards
│   ├── processed/           # Ignored manifests, tokenizer and processed shards
│   └── supplemental/        # Tracked authored pairs; separate experiment
├── notebooks/               # Four executed lessons, presentation helpers
│   ├── assets/              # Original paper figures and authored schematics
│   └── evidence/            # Historical measurements with source hashes
├── src/
│   ├── data/                # Streaming, cleaning, BPE and input contracts
│   ├── models/              # Transformer implementation
│   ├── training/            # Engine, checkpoints and experiment runners
│   ├── evaluation/          # Decoding, model service and offline evaluation
│   └── utils/               # Reserved; currently empty
├── scripts/                 # CLI entry points, not duplicate models
├── tests/                   # Data, model, training, API and notebook checks
├── checkpoints/             # Ignored weights and experiment reports
├── logs/                    # Ignored runtime output
├── docs/
│   ├── guides/              # End-to-end local operation manual
│   ├── features/            # Architecture and data/serving contracts
│   └── phases/              # Historical measurements and closure decisions
├── requirements.txt         # Runtime; original CUDA build pinned
├── requirements-notebooks.txt
├── requirements-dev.txt
├── .python-version
└── .gitignore
```

The direct `src/data`, `src/models`, etc. layout is intentional. This repository is not an installable `src/siyaq` package; run scripts from the repository root. Ignored and empty directories may not exist in a fresh checkout. Hashed research implementations are preserved to avoid invalidating existing checkpoint identities. All FastAPI endpoint declarations now live under `app/routes/`; `src/` has no HTTP framework imports. See the [API structure and launch commands](docs/features/inference/local-api.md).

## Attribution

- Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).
- Ziemski, Junczys-Dowmunt and Pouliquen (2016), *The United Nations Parallel Corpus v1.0*. The United Nations is the information source; see the [source and preparation record](docs/phases/data-preparation/overview.md).

The code, executed explanations and measured limitations are the deliverable of this iteration. Further training is an explicit follow-up experiment, not work running automatically in the background.
