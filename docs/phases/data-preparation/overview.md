# UN Parallel Corpus preparation

The approved source is `Helsinki-NLP/un_pc`, subset `ar-en`, revision
`99a0348ce711ec6b30d5f18d70c0d30c971011c7`: 20,044,478 input pairs in
17 Parquet shards. The direction used by SIYAQ is **English -> Arabic**.

## Storage agreement

Read the source through HTTPS range requests with an explicitly bounded RAM
cache. Never save a raw shard or use a disk-backed Hugging Face dataset cache.
Save normalized candidates, quarantined cleaned text, deduplication metadata,
clean splits, tokenizer artifacts and encoded splits under
`data/processed/un_pc_en_ar/`. Tiny before/after examples in reports and notebook
outputs are for review; they are not a local raw corpus copy.

## Deliverables and sequence

1. Reproducible source inventory and streamed exploration.
2. Conservative normalization, documented quality rules and rejection reasons.
3. Global pair/source/target deduplication, then deterministic content splits.
4. Shared BPE learned from training text only; bounded token encoding.
5. A streaming PyTorch dataset/collator and complete validation reports.
6. Executed notebooks showing decisions, counts, before/after examples and usage.

The project stays on `dev`, following the user's explicit branch preference.
Each coherent, verified change is committed locally. Dataset files are ignored.

## Limits

The corpus is predominantly formal UN language. Human translation of the
documents does not imply flawless automatic sentence alignment. Rule-based
checks do not prove semantic equivalence. The Hugging Face release supplies no
document IDs and only one source split, so our holdouts are content-based, not
an official benchmark or a guarantee of document-level independence.

## Source and attribution

- <https://huggingface.co/datasets/Helsinki-NLP/un_pc>
- <https://www.un.org/dgacm/content/uncorpus>
- Ziemski, Junczys-Dowmunt and Pouliquen (2016), *The United Nations Parallel
  Corpus v1.0*, LREC. Acknowledge the United Nations as the information source.

Corpus artifacts are local research outputs and are not redistributed by Git.
