# Processing a large parallel corpus on a local machine

SIYAQ prepared 20,044,478 English–Arabic pairs without retaining the remote raw Parquet files locally. The design reduces peak working sets by streaming and batching, and moves global deduplication work to disk. It does not eliminate network transfer, intermediate storage or CPU work. This guide documents implemented mechanisms rather than claiming a benchmarked speedup or optimal resource use.

![Network, RAM and disk boundaries](../../../notebooks/assets/data-resource-flow.png)

## Source identity and actual output

The source is `Helsinki-NLP/un_pc`, subset `ar-en`, revision `99a0348ce711ec6b30d5f18d70c0d30c971011c7`; the model direction is English to Arabic. The [preparation record](../../phases/data-preparation/overview.md) contains source attribution, and [release results](../../phases/data-preparation/results.md) record the census.

| Stage | Recorded pairs |
| --- | ---: |
| Input across 17 remote shards | 20,044,478 |
| Quarantined by text rules | 2,541,629 |
| Normalized candidates | 17,502,849 |
| Unique normalized pairs | 15,025,491 |
| Unique English sources | 14,167,637 |
| Unique sources and Arabic targets | 13,951,991 |
| Overlength encoding quarantine | 1,363 |
| Accepted encoded pairs | 13,950,628 |

The last count includes 13,922,872 training, 13,874 validation and 13,882 test pairs. Technical validation passed 537 checks over hashes, rows, uniqueness, sample membership and sequence contracts. There were no unknown-token or exact round-trip rejections in this release. These are historical measurements, not work repeated when opening the guide.

## Where the memory savings come from

The values below come from [data_preparation.json](../../../configs/data_preparation.json) and the reader implementation. They are local bounds on components, **not a global process-RSS ceiling**.

| Mechanism | Current setting | Resource effect and tradeoff |
| --- | --- | --- |
| [HTTP range reader](../../../src/data/remote.py) | 2 MiB blocks, 4 cached blocks per open remote file | Nominal 8 MiB block cache per file; compressed/decoded buffers add more memory |
| Concurrent fetch | 3 producer workers | Overlaps network waits; can increase total RAM/network pressure |
| Bounded producer queue | 6 batch events | Backpressure prevents unlimited fetching ahead of cleaning |
| Arrow scan | 16,384 rows per batch; Parquet pre-buffering disabled | Avoids whole-corpus materialization; long rows still cost more |
| [DuckDB cleaning/deduplication](../../../src/data/pipeline.py) | 512 MB configured memory limit, 2 threads | Global SQL work may spill to disk; not a total Python RAM cap |
| Encoded export | 2,048 pairs per encoding batch, 100,000 rows per part | Bounds Python token lists and enables incremental reads; produces multiple files |
| [PyTorch reader](../../../src/data/dataset.py) | 1,024-row Arrow batches, 4,096-example shuffle buffer | Avoids loading the split; shuffle is bounded rather than a full random permutation |
| Length-aware batching | 64-example buckets within each shuffle buffer | Groups similar lengths to reduce padding; does not enforce a fixed token budget |

Three simultaneously open source files imply roughly 24 MiB of configured HTTP block caches, not 24 MiB total RAM. Arrow decompression, up to six queued batches, DuckDB, Python objects, SentencePiece and the OS use additional memory. The tokenizer fits a bounded sample, but SentencePiece's internal training allocation is not governed by the HTTP or DuckDB limits.

Only the needed columns are scanned, and data is processed in batches instead of building a corpus-sized pandas DataFrame. Cleaning produces normalized candidate and quarantine Parquet with Zstandard compression. Small report examples can contain before/after text; they are not a stored raw shard.

## Global deduplication before splitting

Deduplicating individual batches would miss repeated sentences in other shards. SIYAQ writes normalized candidates, then uses a disk-backed DuckDB database with three global passes: normalized pair, source key, target key. Deterministic ordering chooses retained rows. This deliberately removes some alternative translations as well as duplicates; it is a data-policy tradeoff, not semantic equivalence detection.

Only after those passes does a hash of `seed:source_key` assign rows to train, validation or test. Validation and test each use 10 basis points, or 0.1%, of hash buckets. There is no guarantee of document-disjoint splits because the source does not supply document IDs. Near duplicates and alignment errors can survive.

Disk is the resource that makes these global operations feasible within the configured working-memory budget. At handoff, the processed release occupied approximately 23 GiB locally, including about 13 GiB in `work/`. These are rounded observed footprints, not minimum requirements or peak temporary-space estimates. Allow additional space for spill files, temporary outputs and training checkpoints.

## Train-only BPE and lossless encoding

[tokenization.py](../../../src/data/tokenization.py) deterministically selects 250,000 training pairs for a shared 32,000-token SentencePiece BPE vocabulary. It writes their IDs for audit; validation/test text never fits BPE. A local normalized training sample is retained, so “no raw download” does not mean “no text on disk.”

Both sides are encoded with BOS/EOS. UTF-8 byte fallback covers unseen characters; each encoding is decoded and checked against the cleaned text. Unknown tokens, mismatches or either side exceeding 256 tokens go to explicit quarantine. No truncation hides a lost part of a translation.

Token lists are stored at their actual lengths. The collator pads only the current batch, shifts the target once and counts non-PAD labels. This avoids saving a 256-token array for every short sentence. The [input contract](model-input-contract.md) explains the exact fields and masks.

## Recovery is staged, not universal

- Remote reads retry the unread suffix within a live shard stream, avoiding duplicate yielded rows.
- Completed cleaned shards have receipts with configuration/code fingerprints and artifact hashes. A rerun verifies them and skips their remote reads. An interrupted shard without a receipt is restarted; there is no general row-level disk checkpoint.
- Parquet cleaning outputs use `.partial` paths until their shard completes. Encoding uses temporary split directories, then renames them on success.
- Completed split/tokenizer/encoding manifests allow stage reuse. Some incomplete split exports or encoding directories deliberately raise instead of being overwritten; the manual explains recovery choices.
- [Validation](../../../src/data/validation.py) publishes `ready` only after all checks pass. It rewrites validation and release manifests, which matters once checkpoints record their hashes.

These controls make failures visible and preserve provenance. They do not imply every stage is resumable at every instruction or that remote content is semantically correct.

## Scope of the optimization claim

Implemented: bounded HTTP cache and queue, incremental scans, compressed local shards, disk-backed global deduplication, train-only vocabulary sampling, dynamic padding, bounded length-bucket shuffle and checksummed recovery boundaries.

Not measured: end-to-end speedup versus a naive pipeline, comparative peak RSS, or optimal worker/cache settings. Not implemented: distributed preparation, DDP rank-aware sampling, GPU tokenization, automatic checkpoint retention or a general incremental update pipeline.

The cleaning thresholds also shape coverage. In particular, the minimum of three whitespace-delimited words on each side excludes many short greetings. Formal UN language remains the dominant domain after cleaning. Neither engineering efficiency nor a large accepted row count proves suitability for general conversational translation.

Use [notebook 01](../../../notebooks/01_data_exploration.ipynb) for the census and cleaning discussion, [notebook 02](../../../notebooks/02_data_preparation.ipynb) for real batch inspection, and the [local manual](../../guides/local-training.md) for operations.
