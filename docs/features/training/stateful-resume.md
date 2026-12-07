# Bounded training and stateful resume

`scripts/train.py` continues the custom Transformer on varied pairs from the
existing encoded UN corpus. Select explicit `--fresh`, `--init-checkpoint` or
`--resume` mode. The runner bounds both
optimizer updates and elapsed time, and never downloads or copies raw data.
The notebook retains its safe two-pair, 20-update default.

## Starting and resuming

For direct random initialization, use `python scripts/train.py --fresh --steps 1000`.
The historical smoke warm-start route below remains supported. For accumulation,
resource pilots, data-path selection and full/sampled evaluation, see the
[resource-aware training guide](efficient-training.md).

Run from the project root with the existing virtual environment. The initial
warm start preserves model weights and AdamW moments from the smoke run, but
starts a new learning-rate schedule, data stream, scaler and random state.
It does not pretend to resume the old smoke experiment exactly.

```bash
source .venv/bin/activate
taskset -c 0 python scripts/train.py \
  --init-checkpoint checkpoints/notebook_smoke_20261206T115106828612Z/model.pt \
  --steps 1000
```

For subsequent continuation, use `--resume` with a checkpoint produced by this
runner. `--steps` means the target **total real-data updates**, not additional
updates. The earlier 20 smoke updates are excluded from this counter.

```bash
taskset -c 0 python scripts/train.py \
  --resume checkpoints/TRAINING_RUN/step_0001000.pt \
  --steps 10000
```

Replace `TRAINING_RUN` with the actual folder printed by the runner. The CLI
creates a unique output directory for each invocation and refuses to overwrite
an existing directory. `--device cpu` is available, but stateful continuation
requires the same device type as the saved run. CPU affinity is a workaround
for this machine's previously observed intermittent PyTorch clock assertion;
it is not a requirement of the architecture.

## Training recipe

`configs/training.json` uses batch size 8, AdamW with betas 0.9 and 0.98,
epsilon 1e-9, weight decay 0.0001, label smoothing 0.1 and gradient norm cap 1.
The learning rate warms linearly to 0.0003 over 100 updates and then follows
inverse-square-root decay. These are bounded experiment settings, not a
reproduction of the paper's complete training recipe.

The existing reader supplies complete encoded pairs with length bucketing and
bounded shuffle memory. Neither side is truncated. The training stream rolls
into another epoch only if needed; 10,000 updates do not complete one epoch of
the 13,922,872-pair training split. No reduced dataset is exported.

The runner caches the first 16 validation batches, or 128 pairs at this batch
size, for consistent comparisons. It computes token-weighted, unsmoothed
negative log-likelihood and teacher-forced token accuracy. Training loss uses
label smoothing, so it is not directly comparable with validation NLL. The
test split is not read. These small validation measurements do not establish
translation quality, corpus BLEU or chrF.

## Checkpoint contents and data position

Every 200 completed updates, and at the final step or elapsed-time boundary,
the runner validates and saves weights, optimizer, scheduler, AMP scaler,
Python/PyTorch/CUDA RNG state, epoch and consumed-batch offset. It also stores
training and validation histories, the best validation checkpoint path, model
configuration and data/tokenizer identities. A CPU regression test confirms
that restored updates match uninterrupted updates exactly, including dropout.
This does not guarantee bitwise reproducibility across CUDA versions or GPUs.

Resume rejects changed critical training settings, model implementation,
dataset reader, release manifest, tokenizer or device type. The step target,
wall-time bound and logging interval may change. Stream reconstruction skips
already consumed batches in the saved epoch; this costs reading time, but
does not train those pairs twice. The DataLoader uses a separate seeded
generator so its construction does not disturb restored model RNG state.

Accumulation defaults to one for legacy runs. With multiple microbatches, an
optimizer update weights losses by non-PAD token count, and saved offsets count
consumed microbatches. New version-2 checkpoints also verify training engine
and runner hashes. Version-1 checkpoints remain supported under their original
configuration. Change batch/accumulation/save frequency only for a new experiment.

Each invocation has a soft 900-second budget, checked after each completed
update. Initialization, an individual batch, validation and checkpoint saving
can extend actual elapsed time beyond that boundary. The report records the
stop reason. No background training continues after the process exits.

## Mixed precision and failure handling

CUDA training uses float16 autocast and dynamic gradient scaling. Gradients
are unscaled before clipping and checked before any optimizer update. If
unscaling detects an overflow, the scaler reduces its scale and the same
batch is recomputed, with at most three retries. Invalid attempts do not
update weights, the scheduler, the completed-step counter or the data offset.
Dropout draws can change between retry attempts; the successful checkpoint
captures the resulting RNG state. Each successful history entry records its
retry count. CPU training uses float32.

Non-finite losses, non-AMP gradient failures, non-finite norms without actual
gradient overflow, and exhausted retries remain explicit errors. On a training
failure, `failure.json` records the error and the last fully saved checkpoint;
no partially updated checkpoint is presented as resumable. Recovery resumes
from that saved point in a new directory. Intermediate checkpoints are kept,
not automatically deleted, so longer experiments need a retention policy.

## Verification

`tests/test_continuation.py` covers schedule bounds, configuration signatures,
RNG restoration, iterator position across epochs, exact CPU checkpoint
continuation and callback stopping. A CUDA test injects an infinite gradient
once and verifies that one successful update follows a scale reduction,
without advancing the optimizer or scheduler twice. A separate CPU test
checks that non-finite gradients fail without changing weights.

```bash
taskset -c 0 .venv/bin/python -m unittest discover -s tests -v
```
