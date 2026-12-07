# General domain support data

The small EN to AR supplement adds everyday translation examples to the formal UN training distribution. It contains 300 assistant-authored synthetic pairs in Modern Standard Arabic, not externally sourced or independently human-reviewed translations. It is a support set, not a replacement for a large, diverse parallel corpus or a general translation benchmark.

## Sources and splits

Tracked JSON sources live in `data/supplemental/general_en_ar/`:

| File | Pairs | Purpose |
| --- | ---: | --- |
| `seed_general.json` | 116 | Greetings, introductions, needs, travel, shopping, education and other everyday training examples |
| `seed_patterns.json` | 112 | Negation, questions, tenses, requests, technology and formal training examples |
| `seed_holdouts.json` | 72 | Topic groups reserved for validation and test |

The intended split is 228 training pairs in 28 groups, 36 validation pairs in six groups and 36 test pairs in six other groups. Groups are assigned explicitly, not randomly split row by row. Related greetings and known failing prompts stay together in training. Validation covers gardening, libraries, events, laundry, sports and delivery; test covers cooking, animals, museums, repairs, beaches and recycling. Topic separation does not imply that common vocabulary or grammatical structures are disjoint.

Each source records synthetic provenance and the target register. Where English leaves speaker or addressee gender unspecified, translations may use masculine forms. Independent bilingual review should check meaning, gender, register and alternative translations before expanding this set. Health and safety entries are translation utterances, not medical advice or an emergency service.

## Preparation and overlap audit

Run from the repository root with the existing environment:

```bash
source .venv/bin/activate
taskset -c 0 python scripts/prepare_supplement.py
```

The preparer refuses to overwrite an output directory. Use `--output-dir` for a separate release when changing sources. No downloads, raw UN copies or tokenizer training are involved.

1. Validate schema, provenance, group IDs and split names. Normalize text conservatively with the existing NFC and whitespace policy. Reject empty text, invalid Unicode, reserved markup and missing Latin or Arabic script. One-word sentences are allowed deliberately; the UN corpus minimum word rule would remove useful greetings.
2. Reject duplicate normalized English sources and Arabic target overlaps across supplemental splits. The overlap key ignores punctuation, letter case, combining marks and digit glyph differences; it does not fold distinct Arabic letters. This is lexical overlap detection, not semantic deduplication.
3. Verify the frozen UN release and tokenizer checksums. Decode UN IDs and round-trip seed text through the same tokenizer before comparing overlap keys. Compare supplemental training against all 13,874 UN validation and 13,882 UN test pairs. Quarantine collisions without modifying either UN split.
4. Scan the first 240,000 examples of the epoch-zero training stream, seed 42 and shuffle buffer 4,096. If any supplemental held-out source or target matches this previously consumed prefix, quarantine its entire supplemental group. This audit covers the selected 29,600-step base and the earlier 30,000-step continuation. It is not a scan of the entire 13.9-million-pair training corpus.
5. Select the next 4,096 distinct eligible UN training pairs for rehearsal. Reject overlaps with supplemental holdouts and UN holdouts. Keep sequences of at most 128 tokens for this short experiment; selection is not truncation. This small length-filtered rehearsal pool is not representative of the whole UN corpus.
6. Encode supplemental text with the unchanged 32,000-token shared BPE. Preserve BOS 2 and EOS 3, reserve PAD 0 for collation and reject UNK 1 or sequences exceeding 256 tokens. Never truncate.
7. Save separate train, validation, test and UN rehearsal Parquet files, a quarantine report and a checksummed manifest under ignored `data/processed/general_support_en_ar/`. Each supplemental row retains source, target, group, domain, provenance and token IDs. Source JSON is tracked; generated data and checkpoints stay local and ignored.

The prepared release retained all 300 pairs with zero quarantined records. It scanned 4,119 additional UN rows to select 4,096 rehearsal pairs. The manifest records exact source, tokenizer, release and output hashes.

## Short mixed adaptation

```bash
source .venv/bin/activate
taskset -c 0 python scripts/train_supplement.py \
  --checkpoint checkpoints/training_20261206T130814946135Z/step_0029600.pt \
  --steps 1000 --max-wall-seconds 900
```

This is an explicit warm start from model weights, with fresh AdamW optimizer, scheduler and AMP scaler. It is not an exact continuation of the old UN optimizer or stream. The runner verifies that its overlap audit covers the selected base checkpoint, its epoch and seed, and that the release, reader, model implementation and tokenizer match.

Each batch contains four supplemental training examples and four UN rehearsal examples, independently shuffled and cycled with seed 42. Defaults are peak learning rate 0.0002, 50-step warmup then inverse-square-root decay, label smoothing 0.1 and gradient norm cap 1.0. A maximum of 1,000 updates means 4,000 synthetic and 4,000 UN exposures, including repeats, not 8,000 unique new pairs. Wall time is checked after completed updates; initialization, evaluation and checkpoint I/O can exceed the soft limit.

Every 250 updates, measure unsmoothed token-weighted NLL on the 36 supplemental validation pairs and a fixed first 128 UN validation pairs. Select a snapshot only if supplemental validation NLL improves and UN NLL is no more than 10 percent above the baseline. This guard is a small-sample sanity check, not proof against catastrophic forgetting. If no candidate qualifies, the report evaluates the unchanged base instead and leaves `selected_checkpoint` null.

The test split never contributes gradients, vocabulary training, scheduler decisions or checkpoint selection. Generation is measured once per base and selected snapshot after the split is fixed. Known failing prompts are now explicitly labeled training demonstrations; improvements on them demonstrate fitting, not unseen generalization. Normalized single-reference exact match is reported with the actual translations and is not semantic translation accuracy. Teacher-forced token accuracy is also not sentence translation accuracy.

Every run uses a new `checkpoints/adaptation_<UTC>/` directory containing configuration, progress, history, selected weights and a report. Checkpoints retain base identity, adaptation update count, data hashes, optimizer state and RNG state for inspection, but no exact-resume interface is provided for this experiment. Do not pass them to the old UN continuation runner as stateful resumes.

The runner never changes the served checkpoint or starts a model server. The development app and model worker remain separate. Compare held-out outputs before deciding whether to serve the experimental candidate. See the [experiment results](../../phases/model-development/supplemental-adaptation-results.md) for measured quality and historical serving status.
