# Supplemental adaptation results

The 300-pair synthetic EN to AR support set is prepared locally, and the separate 1,000-update mixed experiment completed on 6 December 2026. Synthetic validation loss improved, but autoregressive outputs still fail basic translation checks. The candidate was not promoted to the running API; the previous UN step-29,600 checkpoint remains the served model.

## Prepared data

The tracked authored sources are in `data/supplemental/general_en_ar/`. The generated release at `data/processed/general_support_en_ar/` contains 228 training, 36 validation and 36 test pairs, plus 4,096 UN rehearsal pairs. All 300 authored pairs passed the implemented structural and overlap gates; zero were quarantined. These are assistant-authored translations requiring independent bilingual review, not a human-certified parallel corpus.

The overlap audit scanned all 27,756 UN holdout pairs and the first 240,000 examples of the previously used training stream. It then scanned another 4,119 training examples to retain the rehearsal pool. The original UN release and tokenizer were unchanged. The [preparation and experiment guide](../../features/supplemental-data/general-domain-support.md) explains normalization, group isolation, the audit boundary and commands.

## Experiment configuration

| Setting | Measured run |
| --- | --- |
| Base checkpoint | `checkpoints/training_20261206T130814946135Z/step_0029600.pt` |
| Run directory | `checkpoints/adaptation_20261206T134618762142Z/` |
| Completed adaptation updates | 1,000 |
| Training exposures | 4,000 synthetic and 4,000 UN examples, with repeated sampling |
| Non-padding target token exposures | 160,582 |
| Batch composition | Four synthetic training pairs and four UN rehearsal pairs |
| Optimizer | Fresh AdamW, peak LR 0.0002, betas 0.9 and 0.98, epsilon 1e-9, weight decay 0.0001 |
| Schedule | 50-update warmup, then inverse square root decay |
| Training loss | Token-normalized cross entropy, label smoothing 0.1 |
| Gradient clipping | Global norm 1.0 after AMP unscale |
| Device | CUDA, NVIDIA GeForce RTX 3060 Laptop GPU |
| Elapsed time | 43.12 seconds including initialization, evaluation and checkpointing |
| Peak allocated CUDA memory | 903.15 MiB, not total reserved VRAM or process RAM |
| Selected snapshot | `step_0001000.pt`, chosen using validation only |

The experiment loaded only the base model weights and deliberately reset optimizer, schedule and scaler state. It did not overwrite or exactly resume the original UN run. The candidate records 29,600 base updates plus 1,000 adaptation updates, with the latter also stored separately. Its update number is not a new offset into the old UN stream.

## Validation and generation

All NLL values below are unsmoothed, token-weighted teacher-forced cross entropy. The synthetic validation set contains 36 pairs and 351 non-padding target tokens. The UN retention sample is a fixed 128 validation pairs and 4,148 target tokens; it is not the full UN validation split.

| Measure | Base | Selected candidate |
| --- | ---: | ---: |
| Synthetic validation NLL | 6.578144 | 6.000915 |
| Synthetic validation token accuracy | 21.94% | 25.64% |
| UN retention sample NLL | 6.372097 | 6.496948 |
| UN retention sample token accuracy | 18.95% | 18.27% |
| Synthetic test normalized exact matches | 0 / 36 | 0 / 36 |
| Known training demonstration exact matches | 0 / 7 | 0 / 7 |

Synthetic validation NLL fell by 8.77%, while UN sample NLL increased by 1.96%. The candidate satisfied the configured 10% UN loss regression guard at each validation point. This guard permits some regression; it does not mean that UN quality improved or that forgetting has been ruled out.

The selected snapshot's synthetic test NLL is 6.341963 over 367 target tokens, with 25.89% token accuracy. Baseline test NLL was not measured. Test loss and generation were not used for checkpoint selection. Generation used greedy decoding, batches of up to eight, and a 48-new-token cap for both snapshots.

The seven previously failing sources, including the abbreviated greeting and the committee and meeting examples, are now training demonstrations. They must not be reported as unseen evaluation. Their output remains incorrect after this short run. Topic-disjoint test outputs also remain unrelated, incomplete or malformed. A zero single-reference exact score is not semantic translation accuracy, but the saved translations show why lower teacher-forced loss is insufficient to claim a usable translator.

Full references and before/after generated Arabic are retained locally in [the machine-readable report](../../../checkpoints/adaptation_20261206T134618762142Z/report.json). The report separates test results from known training demonstrations. No lookup table, hardcoded translation fallback, pretrained translator or external translation API was added.

## Artifacts and reproducibility

The run directory contains `config.json`, `history.json`, `progress.json`, `report.json` and checkpoints at validation-selected steps. The final selected checkpoint SHA-256 is `a00bac20572e48629d40b10c522ab4a9aef4c8fb58a4e5ae3e9d80c33bb66756`. Both the candidate and its preparation manifest record the frozen release and tokenizer identities. Generated Parquet and model files remain ignored by Git; the small source JSON, scripts, tests and documentation are tracked.

All 69 tests passed after the experiment, including eight supplemental-data and mixing tests. The end-to-end preparation fixture checks that UN holdout collisions are quarantined and that a contaminated validation family is excluded as a whole. `pip check` also passed; the feature adds no dependencies. The optional Triton helper again reported missing `Python.h`; eager CUDA execution completed successfully with zero AMP retries. Compiled training support was not established and no system packages were installed.

## Serving decision and next work

The original worker was stopped during GPU work to limit memory pressure, then restored with the same step-29,600 checkpoint. FastAPI app code, model architecture and the UN data release were not changed. The experimental checkpoint is available for inspection, but is not a recommended replacement based on these results.

After restoration, live checks through port 8765 confirmed healthy worker status, the original checkpoint SHA-256 and a successful translation response. Successful HTTP inference does not imply correct translation quality.

The support set is ready for a controlled follow-up experiment, not evidence that the model is ready for general translation. Improving this result requires a broader training and evaluation plan, such as diagnosing source conditioning, verifying reliable fitting on a tiny paired set, and using substantially more diverse reviewed parallel data. Those changes were not part of this bounded data-support experiment.
