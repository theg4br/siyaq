# Notebook reading and execution

Read the four `.ipynb` files in numerical order. Code cells have explanatory context, and the implementation remains in `src/`, not copied into a second notebook-only model.

This research iteration is closed as an implementation study. The [paper-to-code guide](../docs/features/transformer/paper-to-code.md) and [data engineering guide](../docs/features/un-corpus/resource-efficient-pipeline.md) provide reference maps; the [local manual](../docs/guides/local-training.md) explains how to reproduce the workflow on another machine. These are companion guides, not Markdown replacements for the notebooks.

| Notebook | Prerequisites | Default behavior |
| --- | --- | --- |
| `01_data_exploration.ipynb` | Tracked evidence; optional existing candidate shards | Historical plots and a bounded local sample; no remote requests |
| `02_data_preparation.ipynb` | Frozen UN release, BPE and encoded train/validation shards | Tiny CPU batches; no tokenizer or dataset changes |
| `03_transformer.ipynb` | Notebook dependencies and tracked evidence | Tiny random CPU examples and meta-device parameter counts; no training |
| `04_inference.ipynb` | Tracked evidence | Recorded translations; no HTTP requests by default |

## Execute the walkthrough

```bash
source .venv/bin/activate
taskset -c 0 python scripts/execute_notebooks.py
```

Run from the repository root. The script uses the project-local `siyaq` kernel and saves fresh cell outputs to the notebooks. CPU pinning reduces exposure to a previously observed clock-initialization issue on this machine; it is not a Transformer requirement. No Python packages or datasets are installed by the execution script.

All four notebooks retain executed outputs. Explanations and graph labels are English; actual Arabic data and generated examples use right-to-left display. No duplicated Markdown versions of the notebooks are retained.

## Know what a figure represents

`assets/` contains SIYAQ schematics and, under `paper/`, attributed original paper figures. Positional vectors come from the actual class. Attention heatmaps use random weights and synthetic features, not learned bilingual alignments. The memory graph is an analytical tensor-size estimate, not measured peak GPU usage.

The README and architecture guide now lead with original Figures 1 and 2 from the paper, also included in notebook 03. Their [attribution and crop provenance](assets/paper/README.md) distinguish them from our supplementary schematics. The original paper images are regenerated with `scripts/extract_paper_figures.py`, not the schematic renderer. Data-flow images describe our pipeline, not the paper's experimental infrastructure.

Training and generation plots use the small JSON snapshots in `evidence/`. Each records its historical role and source-report hashes. Downsampled training points, small validation samples, full validation and synthetic test outputs are labeled separately. Snapshots do not replace original reports or change model identity.

## Refresh presentation assets deliberately

```bash
python scripts/render_notebook_figures.py
python scripts/capture_notebook_evidence.py --refresh
```

Rendering is local and does not load weights. Evidence capture requires the original local manifests and specific measured experiment reports. `--refresh` intentionally replaces these small tracked snapshots without rerunning the experiments. Review the diff before committing a refresh.

Edit explanations directly in `.ipynb` cells. `_support.py` handles display, style and schematics only; it must not acquire cleaning rules, model layers, optimizer loops or translation fallbacks.

## Optional work is opt in

Notebook 03 sets `RUN_TRAINING = False`. Enabling it runs only the configured 20-step smoke experiment in a new folder, not full-corpus continuation. Notebook 04 sets `RUN_LIVE_INFERENCE = False`. Enabling it checks the current local model identity before translating. Neither is needed to review saved outputs.

The former `02_training_data_playground.ipynb` was replaced by the narrated `02_data_preparation.ipynb`. Its predecessor remains recoverable in Git history. No dataset, tokenizer, checkpoint or local backup was removed.
