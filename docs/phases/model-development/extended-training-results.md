# Extended training and translation diagnostics

On 6 December 2026, SIYAQ continued from step 10,000 to step 30,000 on the
existing encoded UN corpus. Full-validation NLL improved, but manual review
of generated sentences still found incorrect translations. This run does not
resolve the reported failure on basic phrases or establish translation quality.

## Training and saved state

The training history contains exactly steps 1 through 30,000, with finite
recorded losses and gradient norms, 240,000 example presentations and
7,996,182 non-padding target labels. The stream is still in epoch 0 at batch
offset 30,000, about 1.72% of the 13,922,872-pair training split. These counters
exclude the original 20 smoke updates; they do not represent 30,000 epochs.

The architecture, tokenizer, data release and training recipe were unchanged.
The first extension session ended with a saved time-limited report at step
14,391 after 4,391 additional updates. Its 1,385.856-second duration exceeded
the soft 900-second bound while training, inference and CUDA tests competed
for a 13 GiB RAM machine with almost full swap. The bound is checked between
updates, not a hard interruption of blocked GPU work or checkpoint writes.

After running tests separately and stopping inference, continuation from
14,391 completed another 15,609 updates in 637.720 seconds. Peak allocated CUDA
memory in this final session was 1,625.00 MiB. The lightweight FastAPI app
remained running, without loaded model weights. Eight overflows after step
10,000 each recovered with one lower-scale retry; no invalid attempt counted
as an optimizer update.

At step 30,000, the fixed 128-pair validation subset had NLL 6.374208 and
teacher-forced token accuracy 18.92%. The best saved subset NLL was 6.372097
at step 29,600, with token accuracy 18.95%. That earlier checkpoint, rather
than the last checkpoint, was selected for the model worker.

## Full validation comparison

The old step-10,000 checkpoint and selected step-29,600 checkpoint were
reloaded separately and evaluated in float32 eval mode on all 13,874 validation
pairs, with batch size 8, no shuffle, 1,735 batches and 461,043 non-padding
target labels. Loss is token-weighted, unsmoothed NLL. No optimizer updates
were performed and the real test split was not opened.

| Checkpoint | Full validation NLL | Teacher forced token accuracy |
|---|---:|---:|
| Step 10,000 | 6.814741 | 15.41% |
| Step 29,600, selected | 6.388330 | 18.43% |

Both checkpoints passed strict loading, finite-parameter checks and unchanged
tokenizer/release identity checks. The selected checkpoint also reproduced
its saved 128-pair validation loss after reload. Selection used only the
small subset during training, not a search over the full-validation scores.

## Basic phrase failures remain

Seven fixed diagnostic prompts covered informal and standard wellbeing
questions, a greeting, thanks, a name question, a committee resolution and
the time of a meeting. Both snapshots generated unrelated text instead of
preserving source meaning on all seven prompts. Even the formal examples
failed, so the result cannot be explained only by informal spelling or a
greeting being outside the UN domain.

Generation used greedy decoding with at most 32 new tokens and no target
reference input. The prompts were not added to training. Exact source/output
pairs are preserved in the local evaluation JSON, not replaced with canned
responses or hidden by the API. The selected model still produces repetitive
UN-style language; lower teacher-forced NLL is not evidence of correct
autoregressive translation. These seven diagnostics are not corpus BLEU,
chrF or a representative quality benchmark.

The run has covered only a small fraction of one epoch. A future experiment
needs a deliberate optimization/training budget and independent translation
evaluation; conversational use also needs an assessment of domain coverage.
This run did not change the architecture, silently add datasets, inject
handwritten translations or claim the reported basic-task problem was fixed.

## Local artifacts and live service

Final run report:
`checkpoints/training_20261206T130814946135Z/report.json`.

Full-validation comparison and exact generated examples:
`checkpoints/training_20261206T130814946135Z/post_training_evaluation.json`.

Last checkpoint for stateful continuation:
`checkpoints/training_20261206T130814946135Z/step_0030000.pt`.

Selected checkpoint for inference:
`checkpoints/training_20261206T130814946135Z/step_0029600.pt`.

Selected checkpoint SHA-256:
`a5bf7fb8a554da385cb7e1412475b0c8922e0d01521224e4b4f9fc02ba9100b0`.

The earlier time-limited session is retained at
`checkpoints/training_20261206T123651436332Z/report.json`. All checkpoint and
evaluation artifacts remain local and ignored by Git. No dataset or previous
checkpoint was deleted or overwritten.

The independent FastAPI worker was restarted on port 8766 with step 29,600;
the app remains on port 8765. Live health, model identity and translation
requests passed. Swagger's Try it out also returned HTTP 200 and reported
`checkpoint_steps: 29600`, with the same incorrect wellbeing translation
seen in the offline diagnostic. See the
[FastAPI guide](../../features/inference/local-api.md) for startup and API use.

All 61 tests passed when run without competing training/inference processes.
The previous optional Triton missing-`Python.h` diagnostic recurred during
greedy inference, but eager inference and the full validation comparison
completed. Compiled/JIT execution remains unvalidated.
