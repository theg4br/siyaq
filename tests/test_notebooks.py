"""Keep review notebooks valid and their explanatory text in English."""

import ast
import io
import json
import re
import tokenize
import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]


class NotebookDocumentationTests(unittest.TestCase):
    def assert_english_explanations(self, source):
        tree = ast.parse(source)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                self.assertNotRegex(ast.get_docstring(node) or "", r"[\u0600-\u06ff]")
        for token in tokenize.generate_tokens(io.StringIO(source).readline):
            if token.type == tokenize.COMMENT:
                self.assertNotRegex(token.string, r"[\u0600-\u06ff]")

    def test_notebooks_validate_and_all_code_cells_parse(self):
        paths = sorted((ROOT / "notebooks").glob("*.ipynb"))
        self.assertEqual([path.name for path in paths], ["01_data_exploration.ipynb", "02_data_preparation.ipynb",
                                                        "03_transformer.ipynb", "04_inference.ipynb"])
        for path in paths:
            notebook = nbformat.read(path, as_version=4)
            nbformat.validate(notebook)
            self.assertEqual(notebook.metadata.kernelspec.language, "python")
            self.assertIn(notebook.metadata.kernelspec.name, {"siyaq", "python3"})
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    self.assert_english_explanations(cell.source)
                else:
                    self.assertNotRegex(cell.source, r"[\u0600-\u06ff]", str(path))

    def test_python_comments_and_docstrings_are_english(self):
        for folder in ("src", "scripts", "tests", "notebooks"):
            for path in (ROOT / folder).rglob("*.py"):
                with self.subTest(path=path):
                    self.assert_english_explanations(path.read_text(encoding="utf-8"))

    def test_markdown_documentation_is_english(self):
        paths = list((ROOT / "docs").rglob("*.md"))
        if (ROOT / "README.md").is_file():
            paths.append(ROOT / "README.md")
        for path in paths:
            self.assertNotRegex(path.read_text(encoding="utf-8"), r"[\u0600-\u06ff]", str(path))

    def test_semantic_review_is_explicit_and_english(self):
        review = json.loads((ROOT / "docs/features/un-corpus/semantic-review.json").read_text())
        self.assertEqual(sum(review["judgment_counts"].values()), review["reviewed_pairs"])
        self.assertIn("before global deduplication", review["scope"])
        for example in review["examples"]:
            self.assertEqual(len(example["pair_id"]), 64)
            for field in ("judgment", "note"):
                self.assertNotRegex(example[field], r"[\u0600-\u06ff]")

    def test_transformer_notebook_requires_opt_in_for_tiny_bounded_training(self):
        config = json.loads((ROOT / "configs/smoke_training.json").read_text())
        self.assertEqual(config["steps"], 20)
        self.assertEqual(config["batch_size"], 2)
        self.assertLessEqual(config["max_example_tokens"], 32)
        notebook = nbformat.read(ROOT / "notebooks/03_transformer.ipynb", as_version=4)
        source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        self.assertIn("run_smoke(RUN_CONFIG", source)
        self.assertIn("RUN_TRAINING = False", source)
        for forbidden in ("500_000", "pd.read_parquet", "shutil.copy", "LAST_CHECKPOINT"):
            self.assertNotIn(forbidden, source)

    def test_inference_notebook_is_offline_by_default(self):
        notebook = nbformat.read(ROOT / "notebooks/04_inference.ipynb", as_version=4)
        source = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        self.assertIn("RUN_LIVE_INFERENCE = False", source)
        self.assertNotIn("load_model_checkpoint(", source)

    def test_architecture_is_explained_not_dumped(self):
        notebook = nbformat.read(ROOT / "notebooks/03_transformer.ipynb", as_version=4)
        prose = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "markdown")
        code = "\n".join(cell.source for cell in notebook.cells if cell.cell_type == "code")
        for concept in ("cross-attention", "post-norm", "queries", "keys", "values", "causal", "FFN"):
            self.assertIn(concept.lower(), prose.lower())
        self.assertNotIn("inspect.getsource", code)
        self.assertGreater(len(prose.split()), 1800)

    def test_portable_evidence_and_schematic_assets_exist(self):
        for name in ("data_release", "training_runs", "generation_examples", "continuation_followup"):
            snapshot = json.loads((ROOT / f"notebooks/evidence/{name}.json").read_text())
            self.assertIn("historical", snapshot["role"])
            self.assertTrue(snapshot["source_sha256"])
            self.assertTrue(all(len(value) == 64 for value in snapshot["source_sha256"].values()))
        for name in ("project-flow", "transformer-overview", "inference-flow", "post-norm-residual"):
            self.assertTrue((ROOT / f"notebooks/assets/{name}.svg").is_file())

    def test_code_cells_have_explanatory_context(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            notebook = nbformat.read(path, as_version=4)
            self.assertEqual(notebook.cells[0].cell_type, "markdown")
            for index, cell in enumerate(notebook.cells):
                if cell.cell_type == "code":
                    self.assertGreater(index, 0)
                    self.assertEqual(notebook.cells[index - 1].cell_type, "markdown", str(path))

    def test_saved_walkthrough_has_completed_outputs_without_errors(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            notebook = nbformat.read(path, as_version=4)
            for cell in notebook.cells:
                if cell.cell_type == "code":
                    self.assertIsNotNone(cell.execution_count, str(path))
                    self.assertFalse(any(output.output_type == "error" for output in cell.outputs), str(path))

    def test_walkthrough_local_links_resolve(self):
        for path in (ROOT / "notebooks").glob("*.ipynb"):
            notebook = nbformat.read(path, as_version=4)
            for cell in notebook.cells:
                if cell.cell_type != "markdown":
                    continue
                for target in re.findall(r"!?\[[^\]]*\]\(([^)]+)\)", cell.source):
                    if target.startswith(("https://", "http://", "#")):
                        continue
                    self.assertTrue((path.parent / target.split("#")[0]).exists(), f"{path}: {target}")


if __name__ == "__main__":
    unittest.main()
