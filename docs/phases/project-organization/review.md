# Project organization and notebook review

This is the historical notebook-organization review. The subsequent [research handoff](research-handoff.md) closes the iteration, adds current operating guides and records the final presentation review. Improvement ideas below are deferred follow-ups, not active work.

The project now has a four-stage notebook route from source selection to inference. Reusable implementation code stays separate, and the existing direct `src` layout is preserved. This reorganization does not alter Transformer weights, data releases or training algorithms.

## Findings and changes

| Finding | Change |
| --- | --- |
| No root guide connected data, model and serving | Added a README with ownership boundaries, prerequisites and research status |
| Notebook 02 was isolated code with a hardcoded local path | Replaced it with a narrated preparation lesson, portable root discovery, BPE examples, teacher forcing and masks |
| Notebook 03 printed classes instead of explaining architecture | Rewrote it around dimensions, equations, diagrams, heads, residuals, parameter counts and executable causal checks |
| Inference and failures were scattered across reports | Added notebook 04 for checkpoint identity, greedy decoding, app/worker separation and actual outputs |
| Notebook execution could train or depend on remote reads | Made training and HTTP requests opt in; exploration reads saved evidence and a bounded optional local sample |
| Figures and historical measurements lacked a presentation boundary | Added offline assets, checksummed evidence snapshots and presentation-only helpers |
| Some reports linked notebooks that no longer existed | Updated the current notebook map without rewriting historical measurements |

## Boundaries retained

At this review, `src/data` owned normalization, tokenization and batching; `src/models` owned architecture; `src/training` owned updates and checkpoints. HTTP code was split between `src/evaluation` and `src/webapp`. The subsequent [application separation](../../features/inference/local-api.md#application-boundary) moved both HTTP boundaries to top-level `app/`, leaving reusable decoding/model services in `src/evaluation`. Scripts remain CLI entry points, not alternative implementations.

The requested direct `src/data` and `src/models` structure remains. An installable `src/siyaq` namespace is a reasonable distribution follow-up, but would change import contracts. A migration should update scripts, tests and documented hash locations without silently breaking exact-resume identity checks.

The release, tokenizer, model implementation and dataset-reader source are untouched. The model file was not split or rewritten because existing checkpoints intentionally record its source hash. The old playground notebook remains recoverable from Git; no weights, data files or local backups were deleted.

## Improvement priorities

Translation quality comes first. Reproduce tiny-pair fitting and investigate whether changing English meaning reliably changes generated Arabic. Keep this diagnostic separate from unseen quality evaluation; the present failures do not establish a specific attention bug.

Next define a broader reviewed parallel-data mixture and an explicit training token budget. The small assistant-authored support set is not independently human-reviewed. More updates on that set alone cannot establish general translation quality.

Add representative held-out autoregressive evaluation with recorded decoding settings and appropriate corpus metrics before promoting candidates. Keep known demonstrations out of generalization claims and evaluate retention beyond the small adaptation guard.

Packaging, CI, checkpoint retention, beam search and KV caching are engineering follow-ups, not features added here. Pre-norm and weight tying are architectural experiments requiring new configurations and checkpoint identities, not silent documentation fixes.

## Verification

All four `.ipynb` notebooks were executed sequentially with training and live HTTP inference disabled. Every code cell completed without an error output. Regression checks cover notebook validity, English prose, filenames, explanatory context, safe flags, evidence provenance and schematic assets, alongside the runtime tests.

The executed walkthrough contains 38 code cells. All 75 regression tests passed and `pip check` reported no broken requirements. Checksum verification confirmed the same model source, dataset-reader source, tokenizer and release manifest as before the reorganization. The running API still reports the selected step-29,600 checkpoint; no replacement model was loaded.

The existing local-kernel TCP encryption warning remains an environment limitation. No new dependency, system header, CUDA Toolkit, dataset download, training run or serving-checkpoint change was introduced. The optional Triton warning documented in earlier training reports is not proof of compiled-training support.
