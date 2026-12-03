# Streaming and cleaning policy

## Source, direction and local storage

The immutable source revision and all thresholds are in
`configs/data_preparation.json`. The upstream `ar-en` label is a language pair,
not the translation direction: the input is always `translation.en`, and the
target is always `translation.ar`. HTTPS byte ranges and an 8 MiB maximum
per-reader RAM block cache are used. No raw Parquet shard is written to disk.
Three producers feed a bounded queue to one vectorized cleaning consumer.

The manifest records upstream LFS SHA-256 values; it does **not** claim that a
complete raw file was downloaded and re-hashed. Immutable URLs, HTTPS, Parquet
schema/row counts, and SHA-256 of every generated local artifact provide the
provenance checks used here. No raw dataset download cache is enabled.

## Transformations, in order

1. Preserve nulls so they remain identifiable, rather than stringifying them.
2. Decode HTML entities. Expand Arabic presentation glyphs only using Unicode
   compatibility normalization; apply NFC to the resulting whole sentence.
3. Restore literal Moses artifacts `@-@`, `@,@`, and `@.@`.
4. Remove decorative tatweel, soft hyphens and directional display controls;
   replace zero-width spaces with spaces; collapse Unicode whitespace.

Keep capitalization, punctuation, numbers, Arabic diacritics, hamza distinctions,
alef maqsura and taa marbuta. Do not stem, remove stopwords, translate, invent
missing text, or replace translations. Model inference uses the same reference
normalizer in `data.cleaning.normalize_text`.

## Pair quality gates

All failed rules are retained in a list; the first is the exclusive primary
reason, so primary counts add up to the rejected row count. Multilabel reason
counts can overlap. Save normalized rejected pairs to a **quarantine**, not a
training split. Rules cover missing text, invalid Unicode, residual markup,
3–160 whitespace-delimited words, at most 2,000 characters, a symmetric word
ratio <= 3.5, and minimum Latin/Arabic letter proportions (0.8 / 0.6).

Script tests are explicitly **not** language identification or semantic scoring.
Pairs with disjoint four-digit year sets on both sides are quarantined. Digits
are converted to comparable values for that test only. Additional years on one
side are allowed if a shared year exists. Spelled-out numbers are not understood
by this rule. It may reject legitimate paraphrases and cannot catch many wrong
translations, so inspect the examples in the executed notebooks.

Thresholds are fixed before splitting, not tuned against test performance.
Long sentences are rejected; text is never silently truncated.

## Global duplicates and holdouts

Compute case-insensitive sentence fingerprints with canonical digit values,
diacritic-insensitive matching keys and normalized punctuation/word boundaries;
the training text remains unchanged. Deduplicate normalized source/target pairs,
then retain one deterministic pair per source and per target. Multiple valid
translations can be removed by this deliberately conservative one-to-one policy.

Apply stable SHA-256 content buckets **after** these global passes:
99.8% train, 0.1% validation and 0.1% test in expectation. Sizes are measured,
not assumed. This is a project-specific holdout, not the official UN evaluation
set. Exact normalized source or target reuse is forbidden across all splits.
Document-level leakage and all semantic near duplicates cannot be ruled out
because the Hugging Face data has no document IDs.

## Run and resume

```bash
source .venv/bin/activate
python -m pip install -r requirements-notebooks.txt
python scripts/prepare_data.py
python -m unittest discover -s tests -v
```

Finished source shards have per-shard receipts with output hashes, row counts
and a code/configuration fingerprint. Resuming verifies completed outputs and
reads only unfinished shards again. Changed code/configurations require a new
output directory. Partial files are never exposed as a complete release.

Metadata/report files are small JSON files; text outputs use compressed Parquet.
Global deduplication spills to disk instead of keeping the whole corpus in RAM.
