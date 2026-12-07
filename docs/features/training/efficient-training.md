# Resource-aware training and evaluation tools

These additions make it possible to start directly from random weights, accumulate a larger effective batch with a small device microbatch, measure a bounded pilot and evaluate a checkpoint without changing its release. They do not change the Transformer math or establish a faster or better translator.

The original `configs/training.json` and frozen data/tokenizer/model identities remain unchanged. The separate [example configuration](../../../configs/efficient_training.json) uses microbatch 4 and accumulation 4 (nominal 16 examples per optimizer update), validates on 32 microbatches (128 pairs), and saves every 1,000 updates. It retains the old optimizer/LR values as an example, not an optimized recipe. It is a **new experiment configuration**, not suitable for exact resume of the old 50,000-update run.

## Commands from the repository root

Use the activated Python 3.12 `.venv` and a ready local data release. See the [full local manual](../../guides/local-training.md) for installation and preparation. Choose unused output directories.

### Measure a small pilot before choosing a batch

```bash
python scripts/benchmark_training.py \
  --batch-size 4 --accumulation-steps 4 \
  --steps 20 --max-wall-seconds 120 \
  --device cuda --output-dir checkpoints/pilot_b4_a4
```

This performs actual updates on a **new randomly initialized model** and saves its diagnostic artifacts, leaving all existing weights alone. Bounds are 1–100 optimizer updates and 1–600 soft seconds. It uses one validation microbatch and saves only at the last/time-limit boundary. `benchmark.json` reports target tokens, end-to-end tokens/second, elapsed time, completed updates and CUDA allocated/reserved peaks.

The timing includes startup, checksum reads, data loading, validation and serialization. No warmup interval is removed, so this is an operational resource pilot, not a kernel benchmark. Compare candidates with the same seed, data, effective example budget and hardware, and account for caching/order effects. Accumulation can be slower than a large physical batch; its main benefit is activation-memory control. The script does not auto-tune batches or catch OOM and silently lower them.

### Start a real experiment without a smoke warm start

```bash
python scripts/train.py --fresh \
  --config configs/efficient_training.json \
  --data-dir data/processed/un_pc_en_ar \
  --steps 10000 --max-wall-seconds 900 \
  --device cuda --output-dir checkpoints/efficient_01
```

`--fresh`, `--init-checkpoint` and `--resume` are mutually exclusive. Fresh mode creates the configured Transformer and new optimizer/scheduler/scaler/RNG state. `--init-checkpoint` retains weights and optimizer moments but resets the stream and schedule as before. It is not a weights-only initialization. Both `train.py` and `train_smoke.py` now accept `--data-dir`.

`--batch-size`, `--accumulation-steps`, `--max-wall-seconds` and `--validate-every` override config values explicitly. The effective settings are saved in the run's `config.json`. The step/time bounds refer to optimizer updates, not microbatches or epochs. The soft time limit is checked after a completed accumulated update; a long update/initialization/save can exceed it.

### Resume at an optimizer boundary

```bash
python scripts/train.py \
  --config checkpoints/efficient_01/config.json \
  --resume checkpoints/efficient_01/step_0010000.pt \
  --steps 20000 --max-wall-seconds 900 \
  --device cuda --output-dir checkpoints/efficient_02
```

The example assumes 10,000 updates were reached. If time-limited, use the actual `last_checkpoint` printed in the report. Using the saved effective config preserves CLI overrides. The checkpoint includes the epoch and number of **consumed microbatches**, not `optimizer_step × batch_size`. A window can cross an epoch boundary; its saved stream position still denotes the first unconsumed batch on resume.

New checkpoints use `training_state_version=2` and record hashes of the training engine and runner in addition to existing model, reader and data identities. Version 1 checkpoints remain readable and resumable with their original accumulation=1 configuration. The version-2 runner refuses changed engine/runner hashes. The one-microbatch update preserves the prior math; regression tests exercise the legacy path, rather than claiming universal cross-device bitwise identity.

Changing accumulation, microbatch size, validation interval or other critical settings is a new experiment, not exact resume. Only total step target, wall-time budget and logging interval may change. The older supplemental adaptation runner still accepts only its version-1 base/checkpoint audit contract; do not pass a new version-2 run to it as if support had been added.

## Correct token-weighted accumulation

For microbatch `i`, let `L_i` be mean cross entropy over its `n_i` non-PAD labels. One optimizer update differentiates:

```text
L_window = sum(n_i * L_i) / sum(n_i)
```

A simple average of microbatch means is incorrect when label counts differ. The engine counts actual labels rather than trusting `ntokens` metadata, backpropagates each weighted contribution and releases its graph before the next forward pass. Only the CPU input window and accumulated gradients persist. A short final finite window is normalized by its own token count and still produces one update; an empty input fails explicitly.

With CUDA AMP the scale remains constant across the window. Unscaling, gradient clipping, optimizer stepping, scaler updating and scheduler stepping each happen once per completed optimizer update. An overflow discards all window gradients and retries the same complete window with a lower scale, without consuming new examples. At most three retries are allowed. This follows the accumulation boundary described in the official [PyTorch AMP examples](https://docs.pytorch.org/docs/stable/notes/amp_examples.html).

Without dropout, accumulated and physically concatenated batches match within floating-point tolerance in the unequal-length test. Dropout/random draws and floating-point operation order can differ in general; accumulation is not a promise of bitwise equivalence to every large-batch execution. Exact CPU save/resume is tested with dropout enabled using the same accumulated configuration.

## Save frequency and reporting

Validation and checkpoint writing remain coupled through `validate_every`. For a **new** run, a larger interval reduces validation and storage overhead; it also increases the unsaved work at risk and reduces selection frequency. The example moves from every 200 to every 1,000 updates. Last/time-limit boundaries still save. No existing checkpoint is deleted and there is no automatic retention/garbage collection.

Reports add `accumulation_steps`, `nominal_effective_batch_size`, `new_target_tokens`, `end_to_end_target_tokens_per_second` and peak CUDA reserved memory. History records actual `microbatches`, `examples` and non-PAD `tokens` per update. Nominal batch size can differ from actual examples near a finite/epoch tail.

## Evaluate the actual checkpoint

```bash
python scripts/evaluate.py \
  --checkpoint checkpoints/efficient_01/step_0010000.pt \
  --data-dir data/processed/un_pc_en_ar \
  --full-split --batch-size 8 \
  --generate-examples 8 --max-new-tokens 64 \
  --device cuda --output-dir logs/efficient_01_validation
```

Replace the path with a real checkpoint. Default split is validation; default scope without `--full-split` is 16 batches. `--max-batches N` explicitly bounds it. The report distinguishes full/sampled evaluation and records evaluated pair/token counts, unsmoothed token-weighted NLL, teacher-forced accuracy, hashes, device and elapsed time. All weights must be finite and checkpoint/release/tokenizer identities must match.

Generation uses only the first requested evaluated examples, capped at 100. Each includes source, reference, actual greedy output, pair ID and a flag for hitting the generation limit. These are qualitative examples, **not BLEU/chrF or a representative corpus generation score**. `--generate-examples 0` skips decoding. `--split test` requires an explicit choice and should be reserved for final evaluation, not model selection.

No optimizer update, release revalidation, tokenizer fitting, deployment or automatic best-checkpoint promotion occurs. Results go into a new `logs/evaluation_...` directory by default. A failure is recorded and propagated; mismatches are never bypassed.

## Current boundary

The [verification record](../../phases/model-development/resource-tools-results.md) reports the actual two-update CUDA pilot, one-update resume and bounded evaluation of the retained research checkpoint.

This work adds memory-aware accumulation and reproducible operational tools, not FlashAttention, compilation, activation checkpointing, token-budget batching, DDP, beam search or KV caching. All experiments still require realistic training/data budgets and quality evaluation. The historical poor translations remain the latest quality evidence. Tests and small resource checks validate execution paths, not a new trained model.
