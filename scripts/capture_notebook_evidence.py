#!/usr/bin/env python3
"""Capture small, traceable measurement snapshots; never read full data shards."""

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def capture(output, *, refresh=False):
    output = Path(output)
    if output.exists() and not refresh:
        raise FileExistsError("Use --refresh to intentionally update recorded notebook evidence")
    sources = {}

    def read(relative):
        path = ROOT / relative
        raw = path.read_bytes()
        sources[relative] = hashlib.sha256(raw).hexdigest()
        return json.loads(raw)

    un = "data/processed/un_pc_en_ar/"
    release = read(un + "release_manifest.json")
    cleaning = read(un + "cleaning_report.json")
    clean = read(un + "clean_manifest.json")
    inventory = read(un + "source_manifest.json")
    data = {"release": release, "statistics": cleaning["statistics"], "filter_counts": cleaning["counts"],
            "raw_files_saved": cleaning["raw_files_saved"], "deduplication_counts": clean["deduplication_counts"],
            "source_inventory": {key: inventory[key] for key in ("dataset", "revision", "expected_rows", "files")},
            "supplement": read("data/processed/general_support_en_ar/manifest.json")}
    smoke = read("checkpoints/notebook_smoke_20261206T115106828612Z/report.json")
    continuation = read("checkpoints/training_20261206T130814946135Z/report.json")
    full = read("checkpoints/training_20261206T130814946135Z/post_training_evaluation.json")
    adaptation = read("checkpoints/adaptation_20261206T134618762142Z/report.json")
    runs = {"smoke": smoke,
            "continuation": {key: continuation[key] for key in ("completed_steps", "training_examples_seen", "config",
                                                               "validation_history", "release_manifest_sha256", "tokenizer_sha256")},
            "full_validation": [{key: row[key] for key in ("checkpoint", "checkpoint_sha256", "completed_steps",
                                                            "validation_pairs", "validation")} for row in full["checkpoints"]],
            "adaptation": {key: adaptation[key] for key in ("adaptation_steps", "elapsed_seconds", "config", "baseline",
                                                            "selected_metrics", "validation_history", "exposures", "selected_checkpoint",
                                                            "selected_checkpoint_sha256", "serving_changed")}}
    history = continuation["history"]
    runs["continuation"]["history_plot"] = history[::50] + ([history[-1]] if history[-1] != history[::50][-1] else [])
    generation = {"un": [{"completed_steps": row["completed_steps"], "checkpoint_sha256": row["checkpoint_sha256"],
                          "examples": row["examples"]} for row in full["checkpoints"]],
                  "adaptation_before": adaptation["baseline_generation"], "adaptation_after": adaptation["selected_generation"]}
    output.mkdir(parents=True, exist_ok=True)
    for name, content in [("data_release", data), ("training_runs", runs), ("generation_examples", generation)]:
        document = {"schema_version": 1, "role": "Recorded historical evidence, not a fresh execution",
                    "recorded_on": "2026-12-06", "source_sha256": dict(sources), "measurements": content}
        (output / f"{name}.json").write_text(json.dumps(document, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Captured", name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "notebooks/evidence")
    parser.add_argument("--refresh", action="store_true")
    args = parser.parse_args()
    capture(args.output_dir, refresh=args.refresh)
