# SIYAQ

English-to-Arabic translation with a Transformer built from scratch in PyTorch, following [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762).

[Architecture walkthrough](notebooks/03_transformer.ipynb) · [Local setup & training](docs/guides/local-training.md) · [Documentation](docs/README.md)

## Transformer

Attention, sinusoidal positions, residual connections, encoder and decoder blocks are implemented in [`src/models/transformer.py`](src/models/transformer.py). No `nn.Transformer`, `nn.MultiheadAttention` or pretrained weights.

<p align="center">
  <a href="notebooks/assets/paper/figure-1-transformer.png">
    <img src="notebooks/assets/paper/figure-1-transformer.png" alt="Original Transformer encoder–decoder architecture from Attention Is All You Need, Figure 1" width="340">
  </a>
</p>

<p align="center"><sub>Vaswani et al. (2017), Figure 1. <a href="notebooks/assets/paper/README.md">Source and attribution</a> · Click to enlarge.</sub></p>

Our configuration has **3 encoder + 3 decoder blocks**, width **256**, **8 attention heads**, a **1,024-unit FFN** and a shared **32,000-token BPE vocabulary**: 30.1M parameters. It uses post-norm residuals and separate embeddings/output weights. This is smaller than Transformer Base.

<details>
<summary>Scaled dot-product and multi-head attention</summary>

<p align="center">
  <a href="notebooks/assets/paper/figure-2-attention.png">
    <img src="notebooks/assets/paper/figure-2-attention.png" alt="Scaled dot-product and multi-head attention from Attention Is All You Need, Figure 2" width="520">
  </a>
</p>

<p align="center"><sub>Vaswani et al. (2017), Figure 2. <a href="notebooks/assets/paper/README.md">Source and attribution</a>.</sub></p>

`SelfAttention.forward` computes `softmax(QKᵀ / √d_head)V`, with masking before softmax, then concatenates and projects the heads. In cross-attention, queries come from the decoder; keys and values come from the encoder.

</details>

The [paper-to-code guide](docs/features/transformer/paper-to-code.md) maps each diagram block to its implementation, equations and tensor shapes.

## Data

The UN Parallel Corpus pipeline processed **20 million English–Arabic pairs** into **13.92M training pairs**, with **13,874 validation** and **13,882 test pairs**.

It reads remote Parquet shards in bounded batches, cleans text, deduplicates globally on disk, fits BPE on training data only and writes encoded shards. No raw corpus copy is retained locally. The loader streams token sequences and pads each batch dynamically.

See [pipeline design and measured counts](docs/features/un-corpus/resource-efficient-pipeline.md) for the memory/storage tradeoffs and cleaning limits. The formal UN domain is not representative of everyday conversation.

## Notebooks

1. [Explore the corpus](notebooks/01_data_exploration.ipynb) — source, distributions and cleaning decisions.
2. [Prepare model inputs](notebooks/02_data_preparation.ipynb) — BPE, token IDs, target shifting and masks.
3. [Build the Transformer](notebooks/03_transformer.ipynb) — attention, positions, residuals, FFN and training curves.
4. [Run inference](notebooks/04_inference.ipynb) — checkpoint loading, greedy decoding and actual outputs.

Saved outputs are included. Execution does not start downloads or training by default; see [notebook requirements](notebooks/README.md).

## Train locally

Start with the [local manual](docs/guides/local-training.md): Python 3.12 and `venv`, a compatible PyTorch build, data preparation, training and inference. The pinned requirements describe the original Linux/CUDA environment; datasets, tokenizers and checkpoints are not bundled.

Once the environment and processed release are ready:

```bash
source .venv/bin/activate
python scripts/train.py --fresh --config configs/efficient_training.json
```

The [training tools guide](docs/features/training/efficient-training.md) covers gradient accumulation, bounded resource pilots, exact resume and standalone evaluation. For serving, the [FastAPI guide](docs/features/inference/local-api.md) runs the gateway and model worker separately.

## Results and limits

Experiments ran on an **RTX 3060 Laptop GPU (6 GiB)** with roughly **13 GiB RAM** and a short training budget. The main run reached **50,000 updates**, presenting 400,000 examples—about **2.87% of one epoch**.

The selected checkpoint scored **6.1951 validation NLL** and **20.02% teacher-forced token accuracy**, but failed all seven reviewed basic translation prompts. **The saved model is not a usable translator.** Limited compute constrained the experiments; it does not by itself explain the failures. Domain coverage, optimization and source conditioning need further investigation. [Full results](docs/phases/model-development/extended-training-results.md).

## Layout

```text
app/          FastAPI factories, routes and HTTP contracts
src/
  data/       Streaming, cleaning, tokenization and batching
  models/     Transformer implementation
  training/   Training engine and checkpoint state
  evaluation/ Decoding, model service and offline evaluation
scripts/      Runnable entry points
configs/      Data and training settings
notebooks/    Walkthroughs, figures and saved evidence
tests/        Regression tests
docs/         Guides, contracts and experiment reports
```

Run commands from the repository root. Local datasets, checkpoints, logs and `.venv/` are Git-ignored.

## References

- Vaswani et al. (2017), [*Attention Is All You Need*](https://arxiv.org/abs/1706.03762). Original figures reproduced with [attribution and provenance](notebooks/assets/paper/README.md).
- Ziemski, Junczys-Dowmunt and Pouliquen (2016), *The United Nations Parallel Corpus v1.0*. [Source record](docs/phases/data-preparation/overview.md).
