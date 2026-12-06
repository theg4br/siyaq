# SIYAQ

An English-to-Arabic translation research project with a Transformer implemented from PyTorch primitives. The configured model has three encoder blocks, three decoder blocks and width 256. It follows the original encoder–decoder design but is not an exact reproduction of Transformer Base.

**Research status:** data preparation, custom attention, bounded training, checkpoints and a separate FastAPI worker are implemented. Generated translations remain poor. Successful API responses do not establish translation quality.

## Start with the notebooks

These are the primary walkthrough: real `.ipynb` files with explanations, executed cells, diagrams and results.

| Order | Notebook | Main question |
| --- | --- | --- |
| 01 | [Data exploration](notebooks/01_data_exploration.ipynb) | Why this corpus, what survived cleaning, and what remains uncertain? |
| 02 | [Data preparation](notebooks/02_data_preparation.ipynb) | How do pairs become BPE IDs, shifted labels and masked batches? |
| 03 | [Transformer architecture](notebooks/03_transformer.ipynb) | How do Q/K/V, heads, residuals and cross-attention produce logits? |
| 04 | [Inference](notebooks/04_inference.ipynb) | How does a checkpoint generate Arabic, and what do the failures reveal? |

`Run All` does not download a corpus, refit BPE, load another GPU checkpoint or start training. Notebook 02 requires the processed local release. The others use tracked historical evidence and small CPU demonstrations. Optional training and live HTTP inference are off by default. See [notebook usage](notebooks/README.md).

## Project structure

```text
siyaq/
├── configs/                 # Data, smoke and continuation settings
├── data/
│   ├── raw/                 # No downloaded raw corpus retained
│   ├── processed/           # Ignored frozen releases and support data
│   └── supplemental/        # Small tracked assistant-authored pairs
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preparation.ipynb
│   ├── 03_transformer.ipynb
│   ├── 04_inference.ipynb
│   ├── _support.py          # Presentation helpers only
│   ├── assets/              # Offline schematics
│   └── evidence/            # Historical report snapshots and source hashes
├── src/
│   ├── data/                # Reading, cleaning, BPE, validation and batching
│   ├── models/              # Explicit attention and encoder–decoder
│   ├── training/            # Engine, checkpoints and bounded experiments
│   ├── evaluation/          # Greedy decoding and model-owning worker
│   ├── webapp/              # Model-free FastAPI app and HTTP contracts
│   └── utils/               # Reserved; avoid an unstructured helper dumping ground
├── scripts/                 # CLI entry points
├── tests/                   # Data, model, API and notebook regressions
├── checkpoints/             # Ignored local weights and experiment reports
├── logs/                    # Ignored runtime artifacts
├── docs/
│   ├── features/            # Contracts and operational guides
│   └── phases/              # Measured results and decisions
├── requirements.txt         # Runtime and data dependencies
├── requirements-notebooks.txt
└── requirements-dev.txt
```

The direct `src/data`, `src/models` and related layout is retained as requested. This is not an installable `src/siyaq` package yet. Entry points add `src` to their import path; no compatibility aliases or package migration were introduced.

## Environment and checks

Use Python 3.12 and the existing project-local `.venv`. Dependency groups are pinned. On another machine, install `requirements-notebooks.txt` for notebook work or `requirements-dev.txt` for the full test environment, after checking the CUDA build against the driver.

```bash
source .venv/bin/activate
python -m pip check
python -m unittest discover -s tests -v
python scripts/execute_notebooks.py
```

Processed data, tokenizer files and checkpoints are not committed. The local release manifest establishes their identity; notebooks do not prepare missing data automatically.

## Run the development API

Start the worker and app in separate terminals, using the actual local checkpoint:

```bash
source .venv/bin/activate
taskset -c 0 python scripts/serve_model.py \
  --checkpoint checkpoints/training_20261206T130814946135Z/step_0029600.pt \
  --port 8766
```

```bash
source .venv/bin/activate
python scripts/serve.py --port 8765 --model-port 8766
```

Open [Swagger](http://127.0.0.1:8765/docs). See [the API guide](docs/features/inference/local-api.md) for `/health`, `/model`, `/translate`, validation limits and error behavior.

## Results and improvement priorities

The [extended training report](docs/phases/model-development/extended-training-results.md) and [mixed-adaptation report](docs/phases/model-development/supplemental-adaptation-results.md) record actual measurements and remaining failures. The synthetic candidate was not promoted. The [organization review](docs/phases/project-organization/review.md) separates completed organization work from quality diagnostics, broader evaluation and optional packaging follow-ups.
