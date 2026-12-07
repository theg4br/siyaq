# Resource-tool verification, 7 December 2026

This follow-up implements the owner's request for efficient-training scripts. It is an execution check, not another quality-training campaign. Existing research weights, data release and serving selection were not changed. See the [tool guide](../../features/training/efficient-training.md) for commands and limitations.

## Bounded CUDA pilot and resume

The pilot ran with fresh random initialization on the existing ready UN release, microbatch 2, accumulation 2 and two optimizer updates. It consumed eight examples and 183 non-PAD target labels. End-to-end time was 2.9904 seconds, including initialization, reading, validation and saving; the resulting 61.20 labels/second is not steady-state throughput or a comparative speedup. Peak allocated memory was 586.45 MiB; peak reserved memory was 648 MiB.

An independent invocation resumed that checkpoint for one more optimizer update. It consumed four more examples and 93 labels, with no AMP retry. The saved state reached step 3, epoch 0 and six consumed microbatches. Its two-pair validation NLL was 10.5451, as expected for an essentially random model; this is not a translation-quality result.

Local ignored artifacts:

- `checkpoints/pilot_resource_tools_20261207/`: pilot config, report, benchmark and step-2 checkpoint.
- `checkpoints/pilot_resource_tools_resume_20261207/`: resumed report and step-3 checkpoint.

Neither checkpoint replaced the research model. Pilot artifacts are retained rather than silently deleted.

## Independent evaluation

The new evaluation command read the existing step-49,800 checkpoint on CUDA using two validation batches of eight pairs and two greedy examples capped at 16 output tokens. It covered 16 pairs and 561 non-PAD labels, not all 13,874 validation pairs. NLL was 6.179730 and teacher-forced token accuracy was 20.6774%. Elapsed time was 2.8764 seconds. Both generated examples were poor and reached the generation cap; no new quality success is claimed.

The report is local and ignored at `logs/evaluation_tools_20261207/report.json`. The checkpoint SHA-256 remained `725217f9ae795eb928dee545337fc5538aee6ef29d176963301ea0053d5411e8`. No test split, optimizer update, release rewriting or automatic checkpoint promotion was involved. These sampled measurements do not replace the earlier full-validation results.

The optional Triton path emitted the existing missing-`Python.h` compiler diagnostic. Evaluation still completed successfully using the verified eager path. No system headers or dependencies were installed to hide the warning.

## Regression coverage

Tests exercise unequal-length token weighting against a concatenated batch, partial windows, exact CPU accumulated resume with dropout across an epoch boundary, legacy version-1 resume, explicit training origins, critical configuration and source-hash guards, bounded/full evaluation, unchanged checkpoint bytes and whole-window AMP overflow retry. Tiny temporary fixtures validate execution semantics, not corpus quality.

Model source, dataset-reader source, tokenizer and release-manifest hashes remain unchanged. The CUDA pilot and sampled evaluator were run on the existing RTX 3060 Laptop GPU; a fresh full-corpus preparation and installation on another machine were not performed.
