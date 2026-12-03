"""Stream -> normalize/filter -> disk-backed global deduplication -> splits."""

from __future__ import annotations

import json
import queue
import threading
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

from .cleaning import RULES, connection, prepare_batch
from .common import fingerprint, output_root, sha256_file, sql_string, write_json
from .remote import source_inventory, stream_shard

CANDIDATE_COLUMNS = "source, target, source_words, target_words, pair_id, source_key, target_key, source_row"


def _fetch_table(con, sql: str) -> pa.Table:
    return con.sql(sql).to_arrow_table()


def _batch_statistics(con) -> dict[str, Any]:
    names = ["raw_rows", "missing_source", "missing_target", "changed_source", "changed_target",
             "raw_source_characters", "raw_target_characters", "clean_source_characters", "clean_target_characters"]
    values = con.execute("""SELECT count(*), count_if(raw_source IS NULL), count_if(raw_target IS NULL),
        count_if(raw_source IS DISTINCT FROM source), count_if(raw_target IS DISTINCT FROM target),
        coalesce(sum(len(raw_source)),0), coalesce(sum(len(raw_target)),0),
        coalesce(sum(len(source)),0), coalesce(sum(len(target)),0) FROM prepared""").fetchall()[0]
    result = dict(zip(names, map(int, values)))
    result["reasons"] = dict(con.execute("SELECT unnest(reasons) reason, count(*) FROM prepared GROUP BY reason").fetchall())
    result["primary_reasons"] = dict(con.execute("SELECT reasons[1], count(*) FROM prepared WHERE len(reasons)>0 GROUP BY reasons[1]").fetchall())
    for side in ("source", "target"):
        result[f"{side}_word_histogram"] = {str(row[0]): row[1] for row in con.execute(
            f"SELECT least(({side}_words // 10) * 10, 200), count(*) FROM prepared GROUP BY 1"
        ).fetchall()}
    result["examples"] = _fetch_table(con, """SELECT pair_id, raw_source, raw_target, source, target, reasons
        FROM prepared WHERE raw_source IS DISTINCT FROM source OR raw_target IS DISTINCT FROM target OR len(reasons)>0
        QUALIFY row_number() OVER (PARTITION BY coalesce(reasons[1], 'normalization') ORDER BY pair_id) <= 1""").to_pylist()
    return result


def _merge_statistics(total: dict[str, Any], incoming: dict[str, Any]) -> None:
    for key, value in incoming.items():
        if key == "examples":
            pool = total.setdefault(key, []) + value
            groups: dict[str, list] = {}
            for example in sorted(pool, key=lambda item: item["pair_id"]):
                category = example["reasons"][0] if example["reasons"] else "normalization"
                group = groups.setdefault(category, [])
                if len(group) < 3 and not any(item["pair_id"] == example["pair_id"] for item in group):
                    group.append(example)
            total[key] = [example for group in groups.values() for example in group]
        elif isinstance(value, dict):
            counter = Counter(total.get(key, {}))
            counter.update(value)
            total[key] = dict(counter)
        else:
            total[key] = total.get(key, 0) + value


def stream_clean(config: dict[str, Any], inventory: dict[str, Any] | None = None) -> dict[str, Any]:
    """All local sentence files contain normalized text, never the raw corpus."""
    root = output_root(config)
    root.mkdir(parents=True, exist_ok=True)
    inventory = inventory or source_inventory(config)
    write_json(root / "source_manifest.json", inventory)
    identity = fingerprint(config)
    pending = []
    receipts = []
    for file in inventory["files"]:
        stem = Path(file["path"]).stem
        receipt_path = root / "receipts" / f"{stem}.json"
        if receipt_path.exists():
            receipt = json.loads(receipt_path.read_text())
            if receipt["fingerprint"] != identity:
                raise ValueError("Existing data uses a different configuration/code. Choose a new output_dir.")
            for artifact in receipt["artifacts"]:
                path = root / artifact["path"]
                if not path.exists() or sha256_file(path) != artifact["sha256"]:
                    raise ValueError(f"Completed artifact is missing or changed: {path}")
            receipts.append(receipt)
            print(f"Verified completed shard: {file['path']}", flush=True)
        else:
            pending.append(file)

    events: queue.Queue = queue.Queue(maxsize=max(2, config["stream_workers"] * 2))
    stop = threading.Event()

    def emit(event):
        while not stop.is_set():
            try:
                events.put(event, timeout=1)
                return
            except queue.Full:
                pass

    def producer(file):
        last = 0
        try:
            for offset, batch in stream_shard(file, config):
                if stop.is_set():
                    return
                emit(("batch", file["path"], offset, batch))
                last = offset + batch.num_rows
            emit(("end", file["path"], last, None))
        except Exception as error:
            emit(("error", file["path"], 0, error))

    con = connection(config)
    executor = ThreadPoolExecutor(max_workers=config["stream_workers"])
    states = {}
    futures = [executor.submit(producer, file) for file in pending]
    started = time.monotonic()
    seen = sum(receipt["statistics"]["raw_rows"] for receipt in receipts)
    last_progress = 0.0
    finished = 0
    try:
        while finished < len(pending):
            try:
                kind, shard, offset, batch = events.get(timeout=15)
            except queue.Empty:
                print(f"Waiting for HTTPS ranges; processed {seen:,} rows", flush=True)
                continue
            if kind == "error":
                raise RuntimeError(f"Failed streaming {shard}") from batch
            stem = Path(shard).stem
            if shard not in states:
                states[shard] = {"statistics": {}, "writers": {}, "counts": Counter()}
            state = states[shard]
            if kind == "batch":
                prepare_batch(con, batch, config, shard, offset)
                statistics = _batch_statistics(con)
                _merge_statistics(state["statistics"], statistics)
                for category, sql in (
                    ("candidates", f"SELECT {CANDIDATE_COLUMNS} FROM prepared WHERE len(reasons)=0"),
                    ("quarantine", "SELECT source,target,pair_id,source_row,reasons FROM prepared WHERE len(reasons)>0"),
                ):
                    table = _fetch_table(con, sql)
                    table = table.append_column("source_shard", pa.array([shard] * table.num_rows, type=pa.string()))
                    folder = root / category
                    folder.mkdir(exist_ok=True)
                    temporary = folder / f"{stem}.parquet.partial"
                    if category not in state["writers"]:
                        state["writers"][category] = pq.ParquetWriter(temporary, table.schema, compression="zstd")
                    if table.num_rows:
                        state["writers"][category].write_table(table, row_group_size=config["batch_size"])
                    state["counts"][category] += table.num_rows
                seen += batch.num_rows
                if time.monotonic() - last_progress >= 15:
                    print(f"Streamed/cleaned {seen:,}/{inventory['expected_rows']:,} rows; "
                          f"{finished}/{len(pending)} new shards complete; elapsed {time.monotonic()-started:.0f}s", flush=True)
                    last_progress = time.monotonic()
            else:
                if state["statistics"].get("raw_rows", 0) != offset:
                    raise ValueError(f"Row accounting failed for {shard}")
                artifacts = []
                for category, writer in state["writers"].items():
                    writer.close()
                    path = root / category / f"{stem}.parquet"
                    path.with_suffix(".parquet.partial").replace(path)
                    artifacts.append({"path": path.relative_to(root).as_posix(),
                                      "sha256": sha256_file(path), "rows": state["counts"][category]})
                receipt = {"fingerprint": identity, "source_shard": shard, "statistics": state["statistics"],
                           "counts": dict(state["counts"]), "artifacts": artifacts}
                write_json(root / "receipts" / f"{stem}.json", receipt)
                receipts.append(receipt)
                del states[shard]
                finished += 1
                print(f"Committed cleaned shard {shard}: {receipt['counts']}", flush=True)
    finally:
        stop.set()
        executor.shutdown(wait=True, cancel_futures=True)
        for state in states.values():
            for writer in state["writers"].values():
                writer.close()
        con.close()
    total = {}
    counts = Counter()
    for receipt in receipts:
        _merge_statistics(total, receipt["statistics"])
        counts.update(receipt["counts"])
    if total.get("raw_rows") != inventory["expected_rows"]:
        raise ValueError(f"Incomplete corpus: {total.get('raw_rows')} != {inventory['expected_rows']}")
    if total["raw_rows"] != counts["candidates"] + counts["quarantine"]:
        raise ValueError("Filtering row conservation failed.")
    report = {"fingerprint": identity, "scope": "full corpus census", "config": config,
              "counts": dict(counts), "statistics": total, "rules": RULES,
              "source_shards": len(receipts), "raw_files_saved": 0,
              "semantic_equivalence_certified": False}
    write_json(root / "cleaning_report.json", report)
    return report


def deduplicate_and_split(config: dict[str, Any]) -> dict[str, Any]:
    root = output_root(config)
    report = json.loads((root / "cleaning_report.json").read_text())
    if report["fingerprint"] != fingerprint(config):
        raise ValueError("Cleaning report does not match the current configuration/code.")
    manifest_path = root / "clean_manifest.json"
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
        if manifest["fingerprint"] != report["fingerprint"]:
            raise ValueError("Existing split release differs from the cleaning release.")
        return manifest
    work = root / "work"
    work.mkdir(exist_ok=True)
    con = connection(config, str(work / "dedup.duckdb"))
    con.execute(f"SET temp_directory={sql_string(work / 'spill')}")
    con.execute(f"CREATE OR REPLACE VIEW candidates AS SELECT * FROM read_parquet({sql_string(root / 'candidates/*.parquet')})")
    stages = [("unique_pairs", "candidates", "source_key,target_key", "pair_id,source_shard,source_row"),
              ("unique_sources", "unique_pairs", "source_key", "pair_id"),
              ("unique_targets", "unique_sources", "target_key", "pair_id")]
    counts = {"candidates": report["counts"]["candidates"]}
    try:
        for name, source, key, order in stages:
            print(f"Global deduplication: {name}", flush=True)
            con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {source} "
                        f"QUALIFY row_number() OVER (PARTITION BY {key} ORDER BY {order})=1")
            counts[name] = con.execute(f"SELECT count(*) FROM {name}").fetchall()[0][0]
        v, t = config["validation_basis_points"], config["test_basis_points"]
        con.execute(f"""CREATE OR REPLACE VIEW assigned AS
            WITH bucketed AS (
              SELECT *, ('0x' || substr(sha256('{config['seed']}:' || source_key),1,8))::UBIGINT % 10000 AS bucket
              FROM unique_targets)
            SELECT * EXCLUDE(bucket), CASE WHEN bucket < {t} THEN 'test'
              WHEN bucket < {t+v} THEN 'validation' ELSE 'train' END AS split FROM bucketed""")
        split_counts = dict(con.execute("SELECT split,count(*) FROM assigned GROUP BY split").fetchall())
        artifacts = []
        for split in ("train", "validation", "test"):
            if split_counts.get(split, 0) == 0:
                raise ValueError(f"Empty {split} split; adjust holdout fractions for a small fixture.")
            folder = root / "clean" / split
            folder.parent.mkdir(exist_ok=True)
            if folder.exists():
                raise FileExistsError(f"Unfinished previous export exists: {folder}")
            con.execute(f"COPY (SELECT * FROM assigned WHERE split='{split}') TO {sql_string(folder)} "
                        "(FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 32768, PER_THREAD_OUTPUT TRUE, FILE_SIZE_BYTES '128MB')")
            for path in sorted(folder.glob("*.parquet")):
                artifacts.append({"path": path.relative_to(root).as_posix(), "sha256": sha256_file(path),
                                  "rows": pq.read_metadata(path).num_rows, "split": split})
        manifest = {"fingerprint": report["fingerprint"], "deduplication_counts": counts,
                    "split_counts": split_counts, "files": artifacts,
                    "split_policy": "SHA256(seed:normalized-source-key), after global pair/source/target deduplication",
                    "document_disjoint": "not verifiable: source release has no document IDs"}
        write_json(manifest_path, manifest)
        return manifest
    finally:
        con.close()
