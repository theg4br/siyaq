# Documentation map

SIYAQ is a from-scratch Transformer research implementation and data-engineering walkthrough. The latest follow-up adds original paper figures and resource-aware training tools. Begin with the current guides below; phase reports preserve what was measured at the time, including earlier test counts and checkpoint selections.

## Learn and reproduce

| Document | Purpose |
| --- | --- |
| [Paper to code](features/transformer/paper-to-code.md) | Component mapping, equations, shapes and architectural differences |
| [Local training manual](guides/local-training.md) | Fresh machine setup, data preparation/reuse, batching, training and inference |
| [Resource-efficient preparation](features/un-corpus/resource-efficient-pipeline.md) | Memory/storage decisions, data flow and corpus accounting |
| [Resource-aware training](features/training/efficient-training.md) | Fresh initialization, gradient accumulation, bounded pilots and independent evaluation |
| [Notebook route](../notebooks/README.md) | Four real notebooks with explanations and saved outputs |

## Reference contracts

- [Cleaning policy](features/un-corpus/cleaning-policy.md): normalization, rejection rules and their limits.
- [Model inputs](features/un-corpus/model-input-contract.md): BPE, special IDs, target shift, masks and loader usage.
- [Stateful training](features/training/stateful-resume.md): warm start, resume, bounds and identity checks.
- [Local FastAPI](features/inference/local-api.md): app/worker separation and endpoint behavior.
- [Supplemental data](features/supplemental-data/general-domain-support.md): an optional authored-data experiment, not required for the main UN route.

## Historical evidence

- [Completed data release](phases/data-preparation/results.md): full-corpus counts and 537 release checks.
- [Smoke experiment](phases/model-development/smoke-results.md): bounded pipeline exercise, not translation quality.
- [Continuation](phases/model-development/continuation-results.md): earlier training stage.
- [Extended training through 50,000 updates](phases/model-development/extended-training-results.md): checkpoint selection, full validation and generation failures.
- [Supplemental adaptation](phases/model-development/supplemental-adaptation-results.md): measured tradeoffs and failed quality checks.
- [Organization review](phases/project-organization/review.md): module boundaries and notebook reorganization.
- [Research handoff](phases/project-organization/research-handoff.md): closure, resources, retained artifacts and verification.
- [Resource-tool verification](phases/model-development/resource-tools-results.md): measured CUDA pilot, resume and sampled checkpoint evaluation.
- [Application separation](phases/project-organization/app-separation.md): top-level HTTP boundary and preserved serving behavior.

Current entry points are the root README and local manual. Historical commands naming `training_...` directories refer to ignored local artifacts, not files distributed with Git. Source data, tokenizers and weights must be prepared or transferred explicitly.
