"""Verify RAM-only remote I/O configuration and retry row boundaries."""

import io
import sys
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import Mock, patch

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.common import load_config
from data.remote import remote_parquet, stream_shard


class RemoteTests(unittest.TestCase):
    def test_parquet_reader_uses_bounded_memory_cache_without_local_raw_files(self):
        table = pa.table({"translation": pa.array([{"en": "English source.", "ar": "الهدف العربي."}])})
        sink = pa.BufferOutputStream()
        pq.write_table(table, sink)
        content = sink.getvalue().to_pybytes()
        filesystem = Mock()
        filesystem._session = None
        filesystem.open.return_value = io.BytesIO(content)
        config = load_config()
        file = {"url": "https://example.invalid/pinned.parquet", "size": len(content)}
        with patch("data.remote.fsspec.filesystem", return_value=filesystem):
            with remote_parquet(file, config) as parquet:
                self.assertEqual(parquet.metadata.num_rows, 1)
        kwargs = filesystem.open.call_args.kwargs
        self.assertEqual(kwargs["cache_type"], "blockcache")
        self.assertEqual(kwargs["block_size"] * kwargs["cache_options"]["maxblocks"], 8 * 1024 * 1024)

    def test_retry_resumes_after_last_yielded_row_without_duplication(self):
        table = pa.table({"translation": pa.array([{"en": f"Sentence {i}", "ar": f"الجملة {i}"} for i in range(16)])})
        calls = []

        @contextmanager
        def flaky(file, config):
            calls.append(1)
            first_attempt = len(calls) == 1
            parquet = Mock()
            parquet.num_row_groups = 2
            parquet.metadata.row_group.side_effect = lambda group: Mock(num_rows=8)

            def batches(**kwargs):
                for group in kwargs["row_groups"]:
                    yield table.slice(group * 8, 8).to_batches()[0]
                    if first_attempt:
                        raise OSError("simulated interrupted HTTP range")

            parquet.iter_batches.side_effect = batches
            yield parquet

        with patch("data.remote.remote_parquet", flaky), patch("data.remote.time.sleep"):
            rows = [(offset, batch) for offset, batch in stream_shard({"path": "fixture"}, load_config())]
        self.assertEqual([offset for offset, batch in rows], [0, 8])
        all_rows = [row for offset, batch in rows for row in batch.to_pylist()]
        self.assertEqual(len(all_rows), 16)
        self.assertEqual(len({item["translation"]["en"] for item in all_rows}), 16)


if __name__ == "__main__":
    unittest.main()
