"""Conservative normalization and vectorized, reviewable quality rules."""

from __future__ import annotations

import html
import re
import unicodedata
from typing import Any

import duckdb
import pyarrow as pa

SPECIAL = r"[&\uFB50-\uFDFF\uFE70-\uFEFF]"
SPECIAL_RE = re.compile(SPECIAL)
FORMAT_RE = re.compile(r"[\u00AD\u0640\u200E\u200F\u202A-\u202E\u2066-\u2069\uFEFF]")
DIGIT_FROM = "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹"
DIGIT_TO = "01234567890123456789"
RULES = {
    "missing_or_empty": "Missing or empty source/target after normalization.",
    "invalid_unicode": "Replacement character or non-whitespace control character in the input.",
    "markup_or_reserved_token": "Residual XML/HTML markup, entity, or model control-token spelling.",
    "too_short": "Either side has fewer than the configured whitespace-delimited words.",
    "too_long": "Either side exceeds the configured word or character limit; never truncate.",
    "length_ratio": "Symmetric source/target word ratio is above the configured limit.",
    "wrong_source_script": "Too few Latin letters in the English side; a script heuristic, not language ID.",
    "wrong_target_script": "Too few Arabic letters in the Arabic side; a script heuristic, not language ID.",
    "identical_sides": "Identical case-insensitive text on both sides.",
    "disjoint_years": "Both sides contain four-digit years, with no common year; quarantine, do not repair.",
}


def repair_special(text: str) -> str:
    """Decode entities and Arabic presentation glyphs without folding Arabic letters."""
    for _ in range(8):
        decoded = html.unescape(text)
        if decoded == text:
            break
        text = decoded
    return "".join(unicodedata.normalize("NFKC", char)
                   if "\ufb50" <= char <= "\ufdff" or "\ufe70" <= char <= "\ufeff"
                   else char for char in text)


def normalize_text(text: str | None) -> str | None:
    """Reference normalizer, also useful for inference and unit tests."""
    if text is None:
        return None
    if SPECIAL_RE.search(text):
        text = repair_special(text)
    text = unicodedata.normalize("NFC", text)
    for artifact, value in (("@-@", "-"), ("@,@", ","), ("@.@", ".")):
        text = text.replace(artifact, value)
    text = FORMAT_RE.sub("", text).replace("\u200b", " ")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def connection(config: dict[str, Any], database: str = ":memory:") -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(database, config={
        "memory_limit": config["duckdb_memory_limit"], "threads": config["duckdb_threads"],
        "preserve_insertion_order": False,
    })
    con.create_function("repair_special", repair_special, ["VARCHAR"], "VARCHAR")
    return con


def normalization_sql(column: str) -> str:
    return rf"""trim(regexp_replace(
        regexp_replace(
            replace(replace(replace(replace(
                nfc_normalize(CASE WHEN regexp_matches({column}, '[&\x{{FB50}}-\x{{FDFF}}\x{{FE70}}-\x{{FEFF}}]')
                THEN repair_special({column}) ELSE {column} END),
                '@-@', '-'), '@,@', ','), '@.@', '.'), chr(8203), ' '),
            '[\x{{00AD}}\x{{0640}}\x{{200E}}\x{{200F}}\x{{202A}}-\x{{202E}}\x{{2066}}-\x{{2069}}\x{{FEFF}}]', '', 'g'),
        '[\s\p{{Z}}]+', ' ', 'g'))"""


def fingerprint_sql(column: str) -> str:
    return rf"""sha256(trim(regexp_replace(
        regexp_replace(lower(translate({column}, '{DIGIT_FROM}', '{DIGIT_TO}')), '\p{{M}}', '', 'g'),
        '[^\p{{L}}\p{{N}}]+', ' ', 'g')))"""


def prepare_batch(con: duckdb.DuckDBPyConnection, batch: pa.RecordBatch | pa.Table,
                  config: dict[str, Any], shard: str, offset: int) -> None:
    if "translation" in batch.schema.names:
        pairs = batch.column("translation")
        if isinstance(pairs, pa.ChunkedArray):
            pairs = pairs.combine_chunks()
        table = pa.table({"raw_source": pairs.field("en"), "raw_target": pairs.field("ar")})
    else:
        table = pa.table({"raw_source": batch.column("source"), "raw_target": batch.column("target")})
    table = table.append_column("source_row", pa.array(range(offset, offset + table.num_rows), type=pa.int64()))
    con.register("incoming", table)
    minimum, maximum = int(config["min_words"]), int(config["max_words"])
    reject_years = "TRUE" if config["reject_disjoint_years"] else "FALSE"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE prepared AS
        WITH normalized AS (
          SELECT raw_source, raw_target, source_row,
                 {normalization_sql('raw_source')} AS source,
                 {normalization_sql('raw_target')} AS target
          FROM incoming
        ), letters AS (
          SELECT *, regexp_replace(source, '[^\\p{{L}}]', '', 'g') AS source_letters,
                    regexp_replace(target, '[^\\p{{L}}]', '', 'g') AS target_letters,
                    CASE WHEN source IS NULL OR source = '' THEN 0 ELSE len(str_split(source, ' ')) END AS source_words,
                    CASE WHEN target IS NULL OR target = '' THEN 0 ELSE len(str_split(target, ' ')) END AS target_words,
                    list_distinct(regexp_extract_all(translate(source, '{DIGIT_FROM}', '{DIGIT_TO}'), '\\b(?:1[0-9]{{3}}|20[0-9]{{2}})\\b')) AS source_years,
                    list_distinct(regexp_extract_all(translate(target, '{DIGIT_FROM}', '{DIGIT_TO}'), '\\b(?:1[0-9]{{3}}|20[0-9]{{2}})\\b')) AS target_years
          FROM normalized
        ), metrics AS (
          SELECT *, len(regexp_replace(source_letters, '[^\\p{{Latin}}]', '', 'g'))::DOUBLE / nullif(len(source_letters), 0) AS source_latin_fraction,
                    len(regexp_replace(target_letters, '[^\\p{{Arabic}}]', '', 'g'))::DOUBLE / nullif(len(target_letters), 0) AS target_arabic_fraction,
                    greatest(source_words, target_words)::DOUBLE / nullif(least(source_words, target_words), 0) AS word_ratio,
                    sha256(to_json([source, target])) AS pair_id,
                    {fingerprint_sql('source')} AS source_key,
                    {fingerprint_sql('target')} AS target_key
          FROM letters
        )
        SELECT *, list_filter([
          CASE WHEN source IS NULL OR target IS NULL OR source = '' OR target = '' THEN 'missing_or_empty' END,
          CASE WHEN regexp_matches(coalesce(raw_source, '') || coalesce(raw_target, ''), '[\\x00-\\x08\\x0B\\x0C\\x0E-\\x1F\\x7F\\x{{FFFD}}]') THEN 'invalid_unicode' END,
          CASE WHEN regexp_matches(coalesce(source, '') || coalesce(target, ''), '<[^>]+>|&(?:#[0-9]+|#x[0-9A-Fa-f]+|[A-Za-z]+);') THEN 'markup_or_reserved_token' END,
          CASE WHEN least(source_words, target_words) < {minimum} THEN 'too_short' END,
          CASE WHEN greatest(source_words, target_words) > {maximum} OR greatest(len(source), len(target)) > {int(config['max_characters'])} THEN 'too_long' END,
          CASE WHEN word_ratio > {float(config['max_word_ratio'])} THEN 'length_ratio' END,
          CASE WHEN coalesce(source_latin_fraction, 0) < {float(config['min_source_latin_fraction'])} THEN 'wrong_source_script' END,
          CASE WHEN coalesce(target_arabic_fraction, 0) < {float(config['min_target_arabic_fraction'])} THEN 'wrong_target_script' END,
          CASE WHEN lower(source) = lower(target) THEN 'identical_sides' END,
          CASE WHEN {reject_years} AND len(source_years) > 0 AND len(target_years) > 0 AND len(list_intersect(source_years, target_years)) = 0 THEN 'disjoint_years' END
        ], lambda reason: reason IS NOT NULL) AS reasons
        FROM metrics
    """)
    con.unregister("incoming")
