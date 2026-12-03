"""Configuration, provenance and atomic small-file helpers."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path | None = None) -> dict[str, Any]:
    path = Path(path) if path else ROOT / "configs/data_preparation.json"
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["source_language"] != "en" or config["target_language"] != "ar":
        raise ValueError("This release prepares English -> Arabic, not the reverse.")
    if config["min_words"] < 1 or config["max_words"] < config["min_words"]:
        raise ValueError("Invalid word-length thresholds.")
    if not 0 < config["validation_basis_points"] + config["test_basis_points"] < 10000:
        raise ValueError("Holdout fractions must leave a nonempty training range.")
    if config["max_sequence_length"] < 4:
        raise ValueError("Sequence length must leave room for text and BOS/EOS.")
    if len({config[f"{name}_id"] for name in ("pad", "unk", "bos", "eos")}) != 4:
        raise ValueError("Special token IDs must be distinct.")
    return config


def output_root(config: dict[str, Any]) -> Path:
    return ROOT / config["output_dir"]


def fingerprint(config: dict[str, Any]) -> str:
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for name in ("common.py", "remote.py", "cleaning.py", "pipeline.py"):
        path = Path(__file__).with_name(name)
        if path.exists():
            digest.update(name.encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sql_string(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"
