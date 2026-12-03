"""Pinned, range-based Parquet reading with a RAM-only HTTP cache."""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from typing import Any, Iterator
from urllib.parse import quote
from urllib.request import Request, urlopen

import aiohttp
import fsspec
import pyarrow as pa
import pyarrow.parquet as pq


def read_json_url(url: str) -> Any:
    for attempt in range(5):
        try:
            with urlopen(Request(url, headers={"User-Agent": "SIYAQ-data/1.0"}), timeout=60) as response:
                return json.load(response)
        except (OSError, ValueError):
            if attempt == 4:
                raise
            time.sleep(min(2 ** attempt, 8))


def source_inventory(config: dict[str, Any]) -> dict[str, Any]:
    dataset = config["dataset"]
    revision = config["revision"]
    subset = config["subset"]
    base = f"https://huggingface.co/api/datasets/{dataset}"
    tree = read_json_url(f"{base}/tree/{revision}/{subset}?recursive=true&expand=false")
    files = []
    for entry in sorted(tree, key=lambda item: item["path"]):
        if entry["type"] == "file" and entry["path"].endswith(".parquet"):
            files.append({
                "path": entry["path"], "size": entry["size"],
                "upstream_sha256": entry["lfs"]["oid"],
                "url": f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{quote(entry['path'])}",
            })
    if len(files) != config["expected_shards"]:
        raise ValueError(f"Unexpected shard count: {len(files)}")
    return {"dataset": dataset, "revision": revision, "subset": subset,
            "expected_rows": config["expected_rows"], "files": files,
            "compressed_bytes": sum(item["size"] for item in files),
            "storage": "HTTPS ranges; bounded block cache in RAM only; no raw files"}


@contextmanager
def remote_parquet(file: dict[str, Any], config: dict[str, Any]) -> Iterator[pq.ParquetFile]:
    filesystem = fsspec.filesystem(
        "http", skip_instance_cache=True, use_listings_cache=False,
        client_kwargs={"timeout": aiohttp.ClientTimeout(total=180)},
    )
    try:
        with filesystem.open(
            file["url"], "rb", size=file["size"],
            block_size=config["http_block_bytes"], cache_type="blockcache",
            cache_options={"maxblocks": config["http_cache_blocks"]},
        ) as handle:
            parquet = pq.ParquetFile(handle, pre_buffer=False)
            schema = parquet.schema_arrow
            if schema.names != ["translation"]:
                raise ValueError(f"Unexpected remote schema: {schema}")
            translation = schema.field("translation").type
            if not pa.types.is_struct(translation) or set(translation.names) != {"en", "ar"}:
                raise ValueError("Expected a translation struct containing en and ar.")
            yield parquet
    finally:
        if filesystem._session is not None:
            filesystem.close_session(filesystem.loop, filesystem._session)


def stream_shard(file: dict[str, Any], config: dict[str, Any], start_row: int = 0):
    """Retry only the unread suffix; never duplicate an already yielded row."""
    next_row = start_row
    for attempt in range(5):
        try:
            with remote_parquet(file, config) as parquet:
                batch_offset = 0
                first_group = 0
                while first_group < parquet.num_row_groups:
                    count = parquet.metadata.row_group(first_group).num_rows
                    if batch_offset + count > next_row:
                        break
                    batch_offset += count
                    first_group += 1
                for batch in parquet.iter_batches(
                    batch_size=config["batch_size"],
                    row_groups=list(range(first_group, parquet.num_row_groups)),
                    columns=["translation"], use_threads=False,
                ):
                    skip = max(0, next_row - batch_offset)
                    if skip < batch.num_rows:
                        visible = batch.slice(skip)
                        yield batch_offset + skip, visible
                        next_row = batch_offset + batch.num_rows
                    batch_offset += batch.num_rows
            return
        except (OSError, aiohttp.ClientError, TimeoutError) as error:
            if attempt == 4:
                raise
            print(f"Retry {file['path']} after row {next_row:,}: {error}", flush=True)
            time.sleep(min(2 ** attempt, 8))


def raw_sample(config: dict[str, Any], rows_per_shard: int = 150) -> list[dict[str, Any]]:
    """Small, shard-stratified diagnostic sample; not claimed to be a census."""
    result = []
    for file in source_inventory(config)["files"]:
        for offset, batch in stream_shard(file, config):
            for index, pair in enumerate(batch.column("translation").to_pylist()[:rows_per_shard]):
                result.append({"source_shard": file["path"], "source_row": offset + index,
                               "source": pair.get("en"), "target": pair.get("ar")})
            break
    return result
