"""Regression tests for meaning-preserving normalization and quality gates."""

import sys
import unittest
from pathlib import Path

import pyarrow as pa

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from data.cleaning import connection, fingerprint_sql, normalization_sql, normalize_text, prepare_batch
from data.common import load_config


class CleaningTests(unittest.TestCase):
    def setUp(self):
        self.config = load_config()
        self.con = connection(self.config)

    def tearDown(self):
        self.con.close()

    def test_reference_matches_vectorized_and_is_idempotent(self):
        cases = [None, "", "  hello\tworld\n ", "أَكَلَ أحمدٌ التفاحةَ، ثم ذهب؟",
                 "هــذا \u200fنص\u200e عربي", "ﻻ ﷲ", "Caf\u0065\u0301",
                 "a @-@ b @,@ c @.@ d", "&amp;quot;Hello&amp;quot; &amp; bye",
                 "English\u00a0Arabic", "Keep ١٢٣ and 123.", "word\u200bword",
                 "English \u2028 Arabic", "Math ² and ½ stay unchanged."]
        for text in cases:
            with self.subTest(text=text):
                reference = normalize_text(text)
                self.assertEqual(reference, normalize_text(reference))
                self.assertEqual(reference, self.con.execute(
                    f"SELECT {normalization_sql('value')} FROM (SELECT ?::VARCHAR AS value)", [text]
                ).fetchall()[0][0])
        self.assertEqual(normalize_text("أَكَلَ أحمدٌ التفاحةَ، ثم ذهب؟"), "أَكَلَ أحمدٌ التفاحةَ، ثم ذهب؟")

    def rules(self, source, target):
        prepare_batch(self.con, pa.table({"source": [source], "target": [target]}), self.config, "fixture", 0)
        return self.con.execute("SELECT reasons FROM prepared").fetchall()[0][0]

    def test_arabic_digits_are_compared_as_numbers(self):
        self.assertNotIn("disjoint_years", self.rules(
            "The committee met in 1993 today.", "اجتمعت اللجنة اليوم في سنة ١٩٩٣."))
        self.assertIn("disjoint_years", self.rules(
            "The committee met in 1993 today.", "اجتمعت اللجنة اليوم في سنة ١٩٩٤."))

    def test_shared_year_is_not_rejected_for_extra_context(self):
        self.assertNotIn("disjoint_years", self.rules(
            "The resolution adopted in 1993 was discussed in 1994.", "نوقش القرار الصادر في سنة ١٩٩٣ مجددا."))

    def test_missing_and_wrong_direction(self):
        self.assertIn("missing_or_empty", self.rules(None, "هذا نص عربي واضح وصحيح."))
        reasons = self.rules("هذا نص عربي واضح وصحيح.", "This is a valid English sentence.")
        self.assertIn("wrong_source_script", reasons)
        self.assertIn("wrong_target_script", reasons)

    def test_do_not_remove_unknown_markup_or_invalid_bytes_silently(self):
        self.assertIn("markup_or_reserved_token", self.rules(
            "This contains <unk> and other text.", "هذا نص عربي واضح وصحيح."))
        self.assertIn("invalid_unicode", self.rules(
            "This contains a \ufffd replacement character.", "هذا نص عربي واضح وصحيح."))

    def test_length_gate_never_truncates(self):
        source = " ".join(["word"] * 200)
        self.assertIn("too_long", self.rules(source, "هذا نص عربي واضح وصحيح."))
        self.assertEqual(self.con.execute("SELECT source FROM prepared").fetchall()[0][0], source)

    def test_content_fingerprints_ignore_formatting_not_word_boundaries(self):
        def key(text):
            return self.con.execute(f"SELECT {fingerprint_sql('value')} FROM (SELECT ? AS value)", [text]).fetchall()[0][0]
        self.assertEqual(key("Hello, WORLD!"), key("hello world"))
        self.assertEqual(key("سَنَة ١٩٩٣"), key("سنة 1993"))
        self.assertNotEqual(key("now here"), key("nowhere"))


if __name__ == "__main__":
    unittest.main()
