# Transformer development and tiny batch training

## Scope on 6 December 2026

The current phase continues the user's Transformer notebook. It establishes a
reusable custom model, bounded training/evaluation steps, local checkpoints and
greedy inference. It does not launch a full-corpus experiment or claim that a
two-pair checkpoint is a general translator.

The pre-edit notebook contained an interrupted long run, a 500,000-pair wrapper
and a cell that copied one third of the encoded corpus. Its complete working
copy, including pre-existing uncommitted edits, was preserved in the ignored
`local_docs/backups/03_transformer.before_smoke_2026-12-06.ipynb`. Existing reduced
data and old `best_model.pt` / `last_model.pt` checkpoints were left untouched.

## Architecture and mask contract

`src/models/transformer.py` adapts the notebook's explicit Q/K/V attention,
sinusoidal positions, ReLU feed-forward layers, residual connections and
post-layer normalization. Embeddings now use `padding_idx` and square-root
width scaling; attention includes dropout. Fully blocked attention rows have
defined finite backward behavior. No `nn.Transformer`, `nn.MultiheadAttention`
or pretrained weights are used.

The smoke configuration keeps the notebook's width 256, three encoder and
decoder layers, eight heads and expansion four. It has 30,130,688 parameters.
This is a smaller variant, not an exact reproduction of the six-layer,
512-dimensional base model in [Attention Is All You Need](https://arxiv.org/abs/1706.03762).
Embedding/output weights are not tied. The smoke optimizer and schedule are
not a reproduction of the paper's full training recipe.

Every Boolean mask now has **True = blocked**, matching the collator. The old
notebook used the opposite convention consistently inside its model; callers
must not reuse that polarity with the new implementation. Teacher-forcing
shift remains the collator's responsibility. Automated tests cover causal
independence, source-padding invariance, positional capacity and PAD gradients.

## Implemented modules

| Path | Responsibility |
|---|---|
| `src/models/transformer.py` | Custom encoder/decoder and attention components |
| `src/training/engine.py` | Token-normalized loss, capped train/eval loops, clipping and CUDA AMP |
| `src/training/checkpoints.py` | Versioned state dictionaries and restricted checkpoint loading |
| `src/training/smoke.py` | Deterministic small-pair selection and a fresh bounded experiment |
| `src/training/continuation.py` | Bounded real-data training, schedule, validation and stateful resume |
| `src/evaluation/decoding.py` | Bounded autoregressive greedy decoding, source encoded once |
| `scripts/train_smoke.py` | Reproducible CLI with unique output folders and no automatic resume |
| `scripts/train.py` | Explicit warm start or stateful resume with step and time limits |
| `scripts/translate.py` | Inference tied to the checkpoint's tokenizer and data release |
| `app/worker.py`, `app/routes/worker.py`, `src/evaluation/service.py`, `scripts/serve_model.py` | Independent FastAPI boundary around the reusable model service |
| `app/gateway.py`, `app/routes/gateway.py`, `app/contracts.py`, `app/proxy.py`, `scripts/serve.py` | Model-free FastAPI app, typed contracts, HTTP forwarding and generated Swagger |
| `configs/smoke_training.json` | Two examples, at most 32 tokens, 20 updates |
| `notebooks/03_transformer.ipynb` | Executed walkthrough using these same modules |

No new library was installed. Training follows the
[PyTorch AMP gradient-clipping order](https://docs.pytorch.org/docs/2.15/notes/amp_examples.html):
scale loss, backpropagate, unscale gradients, check/clip gradients, optimizer
step, then scaler update. CPU execution uses float32. Non-finite losses fail
explicitly. CUDA gradient overflows retry the same batch with a reduced scale
before any optimizer update, with at most three retries; persistent failures
remain explicit errors.

Checkpoints contain model config, optimizer state, completed steps and data/
tokenizer identities. Loading uses `weights_only=True` with strict state keys;
legacy notebook checkpoints are not auto-loaded. The smoke runner starts a
fresh experiment; the real-data runner restores optimizer, scheduler, scaler,
RNG and iterator position. See
[stateful resume](../../features/training/stateful-resume.md) for commands and
contracts, and [continuation results](continuation-results.md) for measurements.
The [extended training report](extended-training-results.md) records 30,000
updates and a full-validation comparison; basic translation failures remain.
The [supplemental adaptation report](supplemental-adaptation-results.md) records
a separate 300-pair general-domain support set and a bounded mixed experiment.
Its candidate was not promoted because generated translations remain poor.

## Data and experimental limits

The smoke runner reads the existing validated original encoded release directly.
It selects two complete training pairs and two separate validation pairs,
scanning at most 2,048 records per split. Both sides must fit 32 tokens with
BOS/EOS. Nothing is truncated or copied, and the test split is not opened.

The same training batch is repeated for exactly 20 optimizer updates. Fixed
batch acceptance requires lower eval-mode training loss afterwards, finite
losses/gradients, distinct train/validation IDs and matching logits after a
checkpoint reload. This checks mechanics and memorization. Teacher-forced token
accuracy is not BLEU, and the two-pair held-out diagnostic is not a reliable
corpus evaluation or a hyperparameter-selection benchmark.

The existing length-bucket dataset refactor is retained. A regression in its
multiworker file shuffle was corrected: all workers must first partition the
same file permutation before using worker-specific bucket randomness. The
checksum exception contract was restored to `ValueError`. A shuffled-worker
coverage test now protects against duplicated or omitted examples.

## Run commands

```bash
source .venv/bin/activate
python scripts/train_smoke.py
python scripts/execute_notebooks.py notebooks/03_transformer.ipynb
python -m unittest discover -s tests -v
```

The notebook now defaults to a read-only walkthrough with recorded evidence
and tiny CPU demonstrations. Its opt-in training flag runs only the 20-step
smoke experiment in a new folder. See [the notebook guide](../../../notebooks/README.md).
The CLI does not
call `torch.compile`; the verified experiment uses eager PyTorch rather than a
compiled training path.

To decode with an explicitly selected new checkpoint:

```bash
python scripts/translate.py \
  --checkpoint checkpoints/RUN_DIRECTORY/model.pt \
  --text "The committee approved the resolution." \
  --max-new-tokens 32
```

Replace `RUN_DIRECTORY` with the actual folder printed by the experiment.
The CLI warns that smoke checkpoints are not general translators and refuses
empty or over-capacity input and mismatched tokenizer/release identities.

## Machine specific warnings

The first launch failed during PyTorch import with an internal
`ApproximateClock.cpp` non-monotonic counter assertion, before any training.
A separate import retry succeeded. Measured runs were pinned to one allowed
CPU to reduce exposure to cross-core counter changes; the root cause was not
confirmed. This is a per-process workaround, not an operating-system clock or
driver modification:

```bash
taskset -c 0 .venv/bin/python scripts/train_smoke.py
```

An optional Triton helper emitted a compiler diagnostic because
`/usr/include/python3.12/Python.h` is absent. The measured eager runs completed,
including backward, optimizer updates and checkpoint verification. No system
headers, CUDA Toolkit or new Python packages were installed. A simple eager
optimizer probe with `TORCHDYNAMO_DISABLE=1` also passed, but that variable did
not eliminate the diagnostic in the complete smoke run. Jupyter emitted its
existing local TCP encryption warning. These warnings must not be confused
with proof that compiled/JIT training is supported on this environment.

## Next phase

The [local inference API](../../features/inference/local-api.md) provides
`GET /health`, `GET /model` and `POST /translate` on loopback port 8765 for
manual testing. It is a development interface, not a production service.
The app serves FastAPI's generated Swagger at `/docs` and OpenAPI at
`/openapi.json`, and talks to the independent model worker on loopback port
8766. Swagger assets use the default CDN. The previous custom explorer was
removed. Restarting the app does not reload weights. Run training, a loaded
worker and CUDA tests sequentially on this RAM-constrained machine.

The bounded real-data runner now adds a learning-rate schedule and stateful
resume. Full-corpus training still needs a measured token budget, checkpoint
retention and independent autoregressive evaluation. Beam search, corpus BLEU/chrF, DDP and a
production inference service are not implemented. Choose experiment duration
and resource budget explicitly before starting a long run.
