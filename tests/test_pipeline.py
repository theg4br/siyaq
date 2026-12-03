"""Exercise streamed cleaning, resume, global deduplication and split isolation."""

import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.cleaning import connection
from data.common import load_config
from data.pipeline import deduplicate_and_split, stream_clean


class PipelineTests(unittest.TestCase):
    def test_stream_resume_deduplication_and_disjoint_splits(self):
        pairs = [{"source": f"The committee approved resolution number {i} today.",
                  "target": f"اعتمدت اللجنة القرار رقم {i} اليوم."} for i in range(600)]
        pairs += [pairs[0], pairs[1], {"source": None, "target": "هذا نص عربي واضح."},
                  {"source": "English", "target": "عربي"}]
        with tempfile.TemporaryDirectory() as temporary:
            config = copy.deepcopy(load_config())
            config.update(output_dir=temporary, expected_rows=len(pairs), expected_shards=1,
                          validation_basis_points=1000, test_basis_points=1000, stream_workers=1)
            inventory = {"files": [{"path": "ar-en/fixture.parquet"}], "expected_rows": len(pairs)}

            def batches(file, options):
                for offset in range(0, len(pairs), 50):
                    yield offset, pa.Table.from_pylist(pairs[offset:offset+50]).to_batches()[0]

            with patch("data.pipeline.stream_shard", batches):
                report = stream_clean(config, inventory)
            self.assertEqual(report["statistics"]["raw_rows"], len(pairs))
            self.assertEqual(report["counts"], {"candidates": 602, "quarantine": 2})
            with patch("data.pipeline.stream_shard", side_effect=AssertionError("Must not re-stream completed input")):
                resumed = stream_clean(config, inventory)
            self.assertEqual(report, resumed)
            manifest = deduplicate_and_split(config)
            self.assertEqual(sum(manifest["split_counts"].values()), 600)
            self.assertEqual(manifest["deduplication_counts"]["unique_pairs"], 600)
            self.assertTrue(all(manifest["split_counts"][split] > 0 for split in ("train", "validation", "test")))
            con = connection(config)
            try:
                paths = [str(Path(temporary) / item["path"]) for item in manifest["files"]]
                con.read_parquet(paths).create_view("release")
                for key in ("pair_id", "source_key", "target_key"):
                    self.assertEqual(con.execute(f"SELECT count(*)-count(DISTINCT {key}) FROM release").fetchall()[0][0], 0)
                self.assertEqual(con.execute("SELECT count(*) FROM release WHERE source NOT LIKE 'The committee%'").fetchall()[0][0], 0)
            finally:
                con.close()
            self.assertTrue((Path(temporary) / "cleaning_report.json").exists())
            self.assertTrue((Path(temporary) / "source_manifest.json").exists())
            self.assertFalse((Path(temporary) / "raw").exists())
            self.assertEqual(deduplicate_and_split(config), manifest)
            receipt = json.loads(next((Path(temporary) / "receipts").glob("*.json")).read_text())
            self.assertTrue(all(pq.read_metadata(Path(temporary) / item["path"]).num_rows == item["rows"] for item in receipt["artifacts"]))


if __name__ == "__main__":
    unittest.main()
