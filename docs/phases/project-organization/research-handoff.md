# Research iteration closure and local handoff

Decision date: 7 December 2026. At the owner's request, this iteration closes as a documented implementation of the Transformer architecture and a reproducible local data/training workflow. No further training, new dataset preparation or model promotion is part of this handoff.

Subsequent same-day request: the owner asked for original paper figures and additional efficient-training scripts. That follow-up is documented in the [resource-aware training guide](../../features/training/efficient-training.md). The closure measurements below remain historical; they are not the current feature inventory or latest test count.

The owner then requested a separate top-level HTTP app and incremental publication to the configured GitHub remote. See the [application boundary](../../features/inference/local-api.md#application-boundary) and [verification record](app-separation.md). The no-push statement below describes the original closure only and has been superseded by that explicit publication request.

## Delivered emphasis

The root README now leads with the paper, the implemented computation and the bounded-memory preparation pipeline. The [paper-to-code guide](../../features/transformer/paper-to-code.md) connects equations, dimensions and component diagrams to the actual classes. It explicitly distinguishes the smaller 3+3-block, width-256 experiment from Transformer Base.

The [data engineering guide](../../features/un-corpus/resource-efficient-pipeline.md) explains HTTP range caches, the bounded producer queue, batch cleaning, disk-backed global deduplication, train-only BPE, encoded shards and length-aware loading. It separates measured counts from design intentions and does not claim a comparative speedup.

The [local manual](../../guides/local-training.md) covers environment selection, fresh preparation, reuse of checkpoint-bound artifacts, a real DataLoader batch, fresh smoke initialization, bounded continuation, exact resume, longer-run settings, inference and troubleshooting. It does not assume access to the original machine's untracked checkpoints. It highlights that revalidation rewrites release identity and can invalidate existing checkpoints.

The four executed `.ipynb` lessons remain the primary teaching walkthrough. Their opening sections now link the handoff guides; architecture and data-flow schematics are embedded where relevant. Code cells and measured outputs are preserved. New standalone attention and resource-flow images are generated locally by the existing Matplotlib renderer as PNG and SVG.

## Structure review and retained boundaries

| Area | Ownership and decision |
| --- | --- |
| `src/data` | All reusable source access, preparation, tokenization and batching |
| `src/models` | Explicit Transformer math; no packaging-driven source move |
| `src/training` | Optimization, bounded experiments and checkpoint state |
| `src/evaluation` / `src/webapp` | Model-owned decoding versus model-free API gateway |
| `scripts` | Thin runnable entry points plus presentation/evidence tools |
| `notebooks` | Narrated lessons, saved outputs, display helpers and schematic assets |
| `docs/guides` | Operational instructions for a fresh reader |
| `docs/features` | Architecture and data/serving contracts |
| `docs/phases` | Historical evidence and decisions, rather than current service status |

The existing direct `src` subpackages are retained as requested. Renaming them into an installable package would change imports and potentially checkpoint source identities without helping this closure. There are no duplicate model implementations in the manual or notebook helpers. Empty reserved directories may not appear in Git.

Historical reports remain intact with their original test counts and measurements. The new [documentation index](../../README.md) distinguishes current operational guides from those reports. Datasets, tokenizer bytes, model/reader source, configuration and checkpoint files were not changed by this documentation work. No dataset, notebook or checkpoint was deleted. The ignored local Arabic guide, if present, is outside this documentation update.

## Resource limits and the evidence boundary

The recorded hardware was an RTX 3060 Laptop GPU with 6 GiB VRAM and approximately 13 GiB host RAM. Constrained compute availability and the chosen short training budget limited the experiments. The final continuation covered 400,000 examples, approximately 2.87% of one training epoch, at 50,000 total updates. These are exposure counts, not 50,000 epochs or a complete training pass.

The selected step-49,800 checkpoint scored full-validation NLL 6.195132 and teacher-forced accuracy 20.02%. Its seven reviewed basic prompts still failed. The last 20,000-update session took 839.70 seconds and peaked at 1,586.88 MiB of allocated CUDA tensor memory. Those observations do not establish full hardware saturation or prove that adding compute would resolve the failures.

Optimization, source conditioning, corpus alignment/domain coverage and representative autoregressive evaluation remain unresolved. Tiny-pair convergence and a controlled source-conditioning comparison were proposed, but not performed as part of this closure. No new successful model result is implied by improved presentation. The paper's original benchmark quality has not been reproduced.

## Retained artifacts and follow-up boundary

- Last exact-resume checkpoint: `checkpoints/training_20261206T141539772124Z/step_0050000.pt`.
- Selected candidate: `checkpoints/training_20261206T141539772124Z/step_0049800.pt`.
- Selected-candidate SHA-256: `725217f9ae795eb928dee545337fc5538aee6ef29d176963301ea0053d5411e8`.
- Full results and failures: [extended training report](../model-development/extended-training-results.md).
- The earlier step-29,600 checkpoint was the last documented serving selection. This is historical; no live service is promised by the handoff.

These files are local and ignored, not shipped with Git. The manual starts from newly generated artifacts for a fresh reader. All retained checkpoints occupied roughly 89 GiB at handoff; retention is an explicit future operational decision, not an automatic cleanup performed here.

Future work requires an explicit new experiment: diagnose learning/source use, define a token budget and representative validation, or broaden reviewed parallel data. Packaging, multi-GPU support, fused attention, beam search and retention automation are not features claimed by this release.

The requested SSH remote `git@github.com:theg4br/siyaq.git` is configured as `origin`. Adding a remote is local configuration, not publication. This handoff makes local commits on `dev`; no push, remote repository creation or branch deletion is performed.

## Verification

All 75 regression tests passed in 15.923 seconds, and `pip check` reported no broken requirements. The test suite exercised tiny temporary fixtures; it did not continue the research model's training. All four notebooks validate, their saved code outputs remain complete and error-free, and the Markdown changes preserve the existing executed cells. Notebook code was not rerun for this prose-only update.

All 100 local Markdown links checked across the README, documentation and notebook guide resolved. Notebook links also passed the existing regression checks. The renderer produced six PNG/SVG diagram pairs; the two new diagrams were visually inspected for readable labels, routing and cropping. Existing diagram outputs were unchanged.

The three executable Python examples in the local manual ran successfully: Python 3.12/project-venv and CUDA allocation checks, read-only release inspection, and a two-example DataLoader batch. That batch had source shape `[2,26]`, shifted target shape `[2,25]` and 44 non-PAD labels. All nine documented primary CLIs returned help successfully. No new dependency was installed.

SHA-256 checks confirmed unchanged model source, dataset reader, tokenizer and release manifest. These checks preserve existing checkpoint compatibility; they are not a rerun of the 537-check full-release audit. Verification did not include a fresh full-corpus preparation, a new research training run or installation on a second machine. The full preparation/training commands were reviewed against their implementations and CLI interfaces rather than executed during closure.
