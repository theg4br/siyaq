# Tiny training results on 6 December 2026

These are historical smoke measurements. The current notebook has since become
an expanded architecture walkthrough, with training off by default. The four
current notebooks and their execution policies are listed in
[the notebook guide](../../../notebooks/README.md).

The executed `notebooks/03_transformer.ipynb` completed a fresh experiment on
two complete short English/Arabic training pairs. It used the same batch for
20 optimizer updates, not 20 epochs or a sample of 500,000 pairs. Two separate
validation pairs were diagnostic only; the test set was not opened.

## Measured notebook experiment

| Measurement | Value |
|---|---:|
| Model parameters | 30,130,688 |
| Encoder / decoder layers | 3 / 3 |
| Model width / heads | 256 / 8 |
| Vocabulary | 32,000 |
| Maximum selected example length | 32 tokens including BOS/EOS |
| Non-padding training labels | 35 |
| Optimizer updates | 20 |
| Eval-mode training loss before | 10.396539 |
| Eval-mode training loss after | 0.062219 |
| Training token accuracy after | 100% |
| Tiny validation loss before | 10.555002 |
| Tiny validation loss after | 9.778543 |
| Tiny validation token accuracy after | 8.82% |
| Training time, synchronized CUDA measurement | 1.071 seconds |
| Experiment time, excluding imports/kernel startup | 4.192 seconds |
| Peak allocated CUDA memory | 600.95 MiB |

GPU: NVIDIA GeForce RTX 3060 Laptop GPU. PyTorch: 2.15.0+cu134.
The process used CPU affinity 0 as a workaround for the machine's observed
intermittent PyTorch clock assertion. Timings are not hardware-independent
performance guarantees.

All five acceptance conditions passed: finite losses/gradients, exactly 20
updates, lower eval-mode fixed-batch loss, matching checkpoint-reload logits,
and disjoint train/validation pair IDs. Autoregressive greedy decoding
reproduced the two training references, as shown in the notebook outputs.
This is memorization evidence, not a general-translation or BLEU result.

## Local artifacts

Notebook report:
`checkpoints/notebook_smoke_20261206T115106828612Z/report.json`.

Notebook checkpoint:
`checkpoints/notebook_smoke_20261206T115106828612Z/model.pt`.

Checkpoint SHA-256:
`8e450742a37c13ae5889f09de937e1c81641e269232a6cf5a0667b172712959d`.

The report includes the exact pair IDs, complete step history, generated
examples, tokenizer identity and release-manifest identity. Both artifact
folders are ignored by Git. The original notebook working copy is preserved
under the ignored `local_docs/backups/` folder.

The CLI was also exercised independently with a fresh run, and
`scripts/translate.py` successfully decoded a training example from the saved
notebook checkpoint. No old model checkpoint or dataset file was overwritten.

## Verification and warnings

All 38 regression tests passed, including causal masking, padding invariance,
finite backward on fully blocked rows, bounded optimization, checkpoint
round-trip and multiworker data coverage with training shuffle enabled.
The three notebooks remain valid; every code cell in the revised Transformer
notebook has executed without error.

The first attempted launch aborted inside PyTorch's clock initialization.
Subsequent pinned runs completed. A missing `Python.h` triggered an optional
Triton compiler diagnostic even in successful eager runs. These environment
issues and the existing local-kernel TCP warning are recorded in
`docs/phases/model-development/overview.md`; compiled/JIT training was not
validated. No system packages or Python dependencies were installed.

Subsequent [real-data continuation](continuation-results.md) adds a scheduler
and stateful resume. Full-corpus training, checkpoint retention, beam search
and corpus-level BLEU/chrF remain future work. This smoke checkpoint establishes
a tested starting point, not a completed translation system.
