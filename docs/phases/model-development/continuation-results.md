# Real data training results on 6 December 2026

The custom Transformer completed 10,000 real-data optimizer updates at batch
size 8, continuing from the earlier two-pair smoke checkpoint. Validation NLL
on a fixed 128-pair subset decreased from 10.272455 to 6.811233. This is an
initial bounded training experiment, not a trained general-purpose translator
or a full-corpus result.

The later [extended training results](extended-training-results.md) cover
30,000 total updates, full-validation evaluation and remaining generation
failures. The measurements below remain the historical 10,000-step result.

## Measured progress

Every row below uses the same 128 validation pairs and 4,148 non-padding
labels. Validation uses unsmoothed, token-weighted NLL with teacher forcing.
The model remains the 30,130,688-parameter, three-layer encoder/decoder variant
with width 256, eight heads and the existing shared 32,000-token BPE.

| Completed real-data updates | Validation NLL | Validation token accuracy |
|---:|---:|---:|
| 0, before continuation | 10.272455 | 3.42% |
| 10, preflight | 10.204625 | 3.50% |
| 1,000 | 7.586170 | 10.90% |
| 2,400, recovery checkpoint | 7.312743 | 12.92% |
| 10,000, final and best checkpoint | 6.811233 | 15.79% |

The saved history accounts for 80,000 training example presentations and
2,663,767 non-padding target labels. The stream remains in epoch 0 at batch
offset 10,000, about 0.57% of the 13,922,872-pair training split. Failed updates
discarded during checkpoint rollback are not included in these saved counters.
The original 20 smoke updates are also excluded from the real-data step count.

The preflight took 4.191 seconds, continuation to step 1,000 took 36.343 seconds,
and the final recovery session from 2,400 to 10,000 took 269.778 seconds for
7,600 new updates. These are per-process runner times, excluding Python import
startup and the separate failed invocation. Peak allocated CUDA memory in the
final session was 1,593.10 MiB. GPU: NVIDIA GeForce RTX 3060 Laptop GPU, 6 GiB;
PyTorch: 2.15.0+cu134. Measured commands used CPU affinity 0 and eager execution.

## Overflow failure and recovery

An earlier attempt to extend step 1,000 to 10,000 stopped with a non-finite
gradient norm. Its last saved checkpoint was step 2,400; all saved parameters
were finite. Its AMP scale was 131,072. The original failure record is retained
at `checkpoints/training_20261206T120430313896Z/failure.json`.

Recovery from that checkpoint reproduced an AMP gradient overflow at step
2,433. The corrected engine reduced the scale from 131,072 to 65,536 and
recomputed the same batch before any optimizer update. Additional overflows
at steps 5,697, 7,798 and 9,961 each recovered with one retry. No invalid
attempt advanced the optimizer or scheduler. Persistent failures still raise
an error; clipping non-finite gradients and applying them is not allowed.

## Local artifacts and continuation

Final and best checkpoint:
`checkpoints/training_20261206T120757425210Z/step_0010000.pt`.

Final report, including complete training and validation histories:
`checkpoints/training_20261206T120757425210Z/report.json`.

Checkpoint SHA-256:
`234d6c1a7667e4e01f27690e71037648c9528004485e42d751f85f7e083be10d`.

The initial 10-step and 1,000-step reports are retained under
`checkpoints/training_20261206T120149460515Z/` and
`checkpoints/training_20261206T120229015609Z/`. Checkpoints and reports remain
local and ignored by Git. No old checkpoint or dataset was deleted, overwritten
or regenerated, and no new dependency was installed.

For another explicitly bounded continuation, the following example targets
20,000 **total** real-data updates. It is a command for a future run, not a run
already executed:

```bash
source .venv/bin/activate
taskset -c 0 python scripts/train.py \
  --resume checkpoints/training_20261206T120757425210Z/step_0010000.pt \
  --steps 20000
```

The [stateful resume guide](../../features/training/stateful-resume.md) explains
the schedule, data position, restored state, compatibility checks and the soft
900-second limit. The Transformer notebook links to these results but keeps
its original safe 20-update default; it does not automatically launch this CLI.

## Verification and remaining limits

All 47 regression tests passed, including an injected CUDA overflow, explicit
failure on non-AMP infinite gradients, exact CPU checkpoint continuation,
data-stream restoration, masking and the existing data-preparation tests.
Notebook validation and English-documentation checks also passed after the
notebook's continuation section was updated. No code cell was changed in that
documentation update; existing smoke outputs are not results of this longer run.

The saved history contains exactly the contiguous steps 1 through 10,000,
with finite losses and gradient norms. Reloading the final checkpoint passed
strict state loading and finite-parameter checks, confirmed the unchanged
release/tokenizer hashes, and reproduced validation NLL and token accuracy
exactly. The scheduler is at step 10,000; AdamW's per-parameter counters are
10,020 because its moments and counters include the initial 20 smoke updates.
The final AMP scale is 65,536.

The 128-pair validation subset is small
and repeatedly inspected, so it is not an independent quality benchmark.
Teacher-forced token accuracy is not translation accuracy. No test-set
evaluation, corpus BLEU/chrF, beam search or full-epoch training was performed.
Larger experiments still require a deliberate duration/token budget and a
checkpoint retention policy.
