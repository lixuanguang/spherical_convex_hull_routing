"""AST conformance tests enforcing repository engineering standards and hygiene."""

from __future__ import annotations

# standard library imports
import ast
import json
from pathlib import Path
import re
import sys
import unittest

# project library imports
import schr


class StandardsConformanceInspector:
    """AST and repository-hygiene checks across source, tests, metadata, and results."""

    BOOL_PREFIXES: tuple[str, ...] = ("is_", "has_", "can_", "should_")
    FILLER_NAMES: frozenset[str] = frozenset(
        {"util" + "s", "helper" + "s", "manage" + "r", "dat" + "a"}
    )
    HEADING_ORDER: tuple[str, ...] = (
        "# standard library imports",
        "# third party imports",
        "# project library imports",
    )

    @staticmethod
    def repo_root() -> Path:
        """Return the repository root path."""
        return Path(__file__).resolve().parents[2]

    @classmethod
    def python_files(cls) -> tuple[Path, ...]:
        """Collect all Python source and test files in deterministic sorted order."""
        root = cls.repo_root()
        files: list[Path] = []
        for folder in (root / "src" / "schr", root / "tests"):
            files.extend(sorted(folder.rglob("*.py")))
        return tuple(files)

    @staticmethod
    def classify_import_module(module_name: str) -> str:
        """Classify a top-level module path as stdlib, third_party, or project."""
        root_pkg = module_name.split(".")[0]
        if root_pkg == "schr":
            return "project"
        if root_pkg in sys.stdlib_module_names:
            return "stdlib"
        return "third_party"

    @classmethod
    def forbidden_any_pattern(cls) -> re.Pattern[str]:
        """Build regex matching the forbidden explicit dynamic typing symbol."""
        token = "A" + "ny"
        return re.compile(rf"\b{token}\b")

    @classmethod
    def forbidden_legacy_term_pattern(cls) -> re.Pattern[str]:
        """Build regex matching deprecated nomenclature terms."""
        acronym = "a" + "tg"
        phrase = "arithmetic" + r"\s+" + "tensor"
        return re.compile(rf"({acronym}|{phrase})", re.IGNORECASE)

    @classmethod
    def forbidden_revision_pattern(cls) -> re.Pattern[str]:
        """Build regex matching forbidden revision tags."""
        v_one = "v" + "1"
        v_two = "v" + "2"
        return re.compile(rf"(?:_|-)({v_one}|{v_two})\b", re.IGNORECASE)

    @staticmethod
    def is_bool_annotation(node: ast.expr | None) -> bool:
        """Return True if an annotation AST node denotes bool."""
        if node is None:
            return False
        return isinstance(node, ast.Name) and node.id == "bool"

    @staticmethod
    def is_bool_literal(node: ast.expr | None) -> bool:
        """Return True if an expression AST node is a boolean constant."""
        return isinstance(node, ast.Constant) and isinstance(node.value, bool)

    @classmethod
    def check_module_docstring_and_future(
        cls, path: Path, tree: ast.Module, lines: list[str]
    ) -> None:
        """Verify module docstring, line lengths, and blank-line-padded future import."""
        for line_no, raw_line in enumerate(lines, 1):
            if len(raw_line) > 100:
                raise AssertionError(
                    f"{path}:{line_no}: line exceeds 100 chars ({len(raw_line)})."
                )
        if not tree.body:
            raise AssertionError(f"{path}: empty Python file.")
        first_stmt = tree.body[0]
        is_docstring = (
            isinstance(first_stmt, ast.Expr)
            and isinstance(first_stmt.value, ast.Constant)
            and isinstance(first_stmt.value.value, str)
        )
        if not is_docstring:
            raise AssertionError(f"{path}: missing top-level module docstring.")
        if len(tree.body) < 2:
            raise AssertionError(f"{path}: missing `from __future__ import annotations`.")
        second_stmt = tree.body[1]
        is_future = (
            isinstance(second_stmt, ast.ImportFrom)
            and second_stmt.module == "__future__"
            and len(second_stmt.names) == 1
            and second_stmt.names[0].name == "annotations"
        )
        if not is_future:
            raise AssertionError(
                f"{path}: second statement must be `from __future__ import annotations`."
            )
        doc_end = first_stmt.end_lineno
        future_line = second_stmt.lineno
        if doc_end is None or future_line != doc_end + 2:
            raise AssertionError(
                f"{path}: expected exactly one blank line before future annotations."
            )
        if lines[doc_end].strip() != "":
            raise AssertionError(f"{path}: line after module docstring must be blank.")
        if len(lines) > future_line and lines[future_line].strip() != "":
            raise AssertionError(
                f"{path}: expected a blank line after `from __future__ import annotations`."
            )

    @classmethod
    def check_import_headings(cls, path: Path, tree: ast.Module, lines: list[str]) -> None:
        """Verify import group headings match stdlib/third-party/project imports cleanly."""
        expected_groups: list[str] = []
        seen_groups: set[str] = set()
        for stmt in tree.body[2:]:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    grp = cls.classify_import_module(alias.name)
                    if grp not in seen_groups:
                        seen_groups.add(grp)
                        expected_groups.append(grp)
            elif isinstance(stmt, ast.ImportFrom):
                if stmt.names and stmt.names[0].name == "*":
                    raise AssertionError(f"{path}: wildcard import is forbidden.")
                if stmt.module is not None:
                    grp = cls.classify_import_module(stmt.module)
                    if grp not in seen_groups:
                        seen_groups.add(grp)
                        expected_groups.append(grp)
            elif (
                isinstance(stmt, ast.If)
                and isinstance(stmt.test, ast.Name)
                and stmt.test.id == "TYPE_CHECKING"
            ):
                for sub_stmt in stmt.body:
                    if isinstance(sub_stmt, ast.Import):
                        for alias in sub_stmt.names:
                            grp = cls.classify_import_module(alias.name)
                            if grp not in seen_groups:
                                seen_groups.add(grp)
                                expected_groups.append(grp)
                    elif isinstance(sub_stmt, ast.ImportFrom) and sub_stmt.module is not None:
                        grp = cls.classify_import_module(sub_stmt.module)
                        if grp not in seen_groups:
                            seen_groups.add(grp)
                            expected_groups.append(grp)
            else:
                break

        heading_map = {
            "stdlib": "# standard library imports",
            "third_party": "# third party imports",
            "project": "# project library imports",
        }
        expected_headings = [heading_map[grp] for grp in expected_groups]

        found_headings: list[tuple[int, str]] = []
        for line_idx, raw_line in enumerate(lines):
            stripped = raw_line.strip()
            if stripped in cls.HEADING_ORDER:
                found_headings.append((line_idx, stripped))

        actual_headings = [item[1] for item in found_headings]
        if actual_headings != expected_headings:
            raise AssertionError(
                f"{path}: import headings {actual_headings} != expected {expected_headings}."
            )
        ordered_indices = [cls.HEADING_ORDER.index(hdg) for hdg in actual_headings]
        if ordered_indices != sorted(ordered_indices):
            raise AssertionError(
                f"{path}: import headings {actual_headings} violate "
                "stdlib/third-party/project order."
            )
        for pos, (line_idx, _) in enumerate(found_headings):
            if pos > 0 and lines[line_idx - 1].strip() != "":
                raise AssertionError(f"{path}: missing blank line before {found_headings[pos][1]}.")

    @classmethod
    def check_ast_nodes(cls, path: Path, tree: ast.Module, text: str) -> None:
        """Verify OOP ownership, no nested/lambda, annotations, docstrings, and naming."""
        rel_path = path.relative_to(cls.repo_root()).as_posix()
        is_src_file = rel_path.startswith("src/schr/")
        is_app_main = rel_path == "src/schr/applications/reproduce_tables.py"

        if cls.forbidden_any_pattern().search(text):
            raise AssertionError(f"{rel_path}: explicit forbidden dynamic type reference found.")
        if cls.forbidden_legacy_term_pattern().search(text):
            raise AssertionError(f"{rel_path}: forbidden legacy terminology reference found.")
        if ("sys." + "path") in text:
            raise AssertionError(f"{rel_path}: sys path mutation/reference is forbidden.")
        if cls.forbidden_revision_pattern().search(path.stem):
            raise AssertionError(f"{rel_path}: filename contains forbidden revision suffix.")
        if path.stem.lower() in cls.FILLER_NAMES:
            raise AssertionError(f"{rel_path}: filler module name is forbidden.")

        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if is_src_file and not (is_app_main and node.name == "main"):
                    raise AssertionError(
                        f"{rel_path}: bare module function `{node.name}` is forbidden in library."
                    )

        for node in ast.walk(tree):
            if isinstance(node, ast.Lambda):
                raise AssertionError(f"{rel_path}: lambda expression at line {node.lineno}.")

            if isinstance(node, ast.ClassDef):
                if node.name.lower() in cls.FILLER_NAMES:
                    raise AssertionError(f"{rel_path}: filler class name `{node.name}`.")
                if cls.forbidden_revision_pattern().search(node.name):
                    raise AssertionError(f"{rel_path}: class `{node.name}` uses revision suffix.")
                if ast.get_docstring(node) is None:
                    raise AssertionError(f"{rel_path}: class `{node.name}` lacks a docstring.")

            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if cls.forbidden_revision_pattern().search(node.name):
                    raise AssertionError(
                        f"{rel_path}: function `{node.name}` uses revision suffix."
                    )
                if ast.get_docstring(node) is None:
                    raise AssertionError(f"{rel_path}: function `{node.name}` lacks a docstring.")
                if node.returns is None:
                    raise AssertionError(
                        f"{rel_path}: `{node.name}` missing return type annotation."
                    )

                all_args = list(node.args.posonlyargs) + list(node.args.args) + list(
                    node.args.kwonlyargs
                )
                for arg_idx, arg in enumerate(all_args):
                    if arg_idx == 0 and arg.arg in ("self", "cls"):
                        continue
                    if arg.annotation is None:
                        raise AssertionError(
                            f"{rel_path}: `{node.name}` arg `{arg.arg}` lacks type annotation."
                        )
                    if cls.is_bool_annotation(arg.annotation) and not arg.arg.startswith(
                        cls.BOOL_PREFIXES
                    ):
                        raise AssertionError(
                            f"{rel_path}: bool arg `{arg.arg}` in `{node.name}` must start "
                            f"with {cls.BOOL_PREFIXES}."
                        )

                for sub_node in ast.iter_child_nodes(node):
                    for inner in ast.walk(sub_node):
                        if inner is not node and isinstance(
                            inner, (ast.FunctionDef, ast.AsyncFunctionDef)
                        ):
                            raise AssertionError(
                                f"{rel_path}: nested function `{inner.name}` inside `{node.name}`."
                            )

            if isinstance(node, ast.AnnAssign):
                if cls.is_bool_annotation(node.annotation):
                    target_name = ""
                    if isinstance(node.target, ast.Name):
                        target_name = node.target.id
                    elif isinstance(node.target, ast.Attribute):
                        target_name = node.target.attr
                    if target_name and not target_name.startswith(cls.BOOL_PREFIXES):
                        raise AssertionError(
                            f"{rel_path}: bool target `{target_name}` at line {node.lineno} "
                            f"must start with {cls.BOOL_PREFIXES}."
                        )

            if isinstance(node, ast.Assign):
                if cls.is_bool_literal(node.value):
                    for target in node.targets:
                        target_name = ""
                        if isinstance(target, ast.Name):
                            target_name = target.id
                        elif isinstance(target, ast.Attribute):
                            target_name = target.attr
                        if target_name and not target_name.startswith(cls.BOOL_PREFIXES):
                            raise AssertionError(
                                f"{rel_path}: bool variable `{target_name}` at line {node.lineno} "
                                f"must start with {cls.BOOL_PREFIXES}."
                            )

            if isinstance(node, ast.Name) and cls.forbidden_revision_pattern().search(node.id):
                raise AssertionError(f"{rel_path}: identifier `{node.id}` uses revision suffix.")
            if isinstance(node, ast.Attribute) and cls.forbidden_revision_pattern().search(
                node.attr
            ):
                raise AssertionError(f"{rel_path}: attribute `{node.attr}` uses revision suffix.")
            if (
                isinstance(node, ast.Constant)
                and isinstance(node.value, str)
                and cls.forbidden_revision_pattern().search(node.value)
            ):
                raise AssertionError(
                    f"{rel_path}: string literal `{node.value}` at line {node.lineno} "
                    "uses revision suffix."
                )

    @classmethod
    def check_test_import_boundary(cls, path: Path, tree: ast.Module) -> None:
        """Verify unit test files import project symbols only from schr.__all__ or CLI main."""
        rel_path = path.relative_to(cls.repo_root()).as_posix()
        if not rel_path.startswith("tests/unit/test_"):
            return
        exported = set(schr.__all__)
        for stmt in tree.body:
            if isinstance(stmt, ast.Import):
                for alias in stmt.names:
                    if alias.name.startswith("schr."):
                        raise AssertionError(
                            f"{rel_path}: direct submodule import `{alias.name}` is forbidden."
                        )
            elif isinstance(stmt, ast.ImportFrom) and stmt.module is not None:
                if stmt.module == "schr":
                    for alias in stmt.names:
                        if alias.name not in exported:
                            raise AssertionError(
                                f"{rel_path}: `{alias.name}` is not exported in schr.__all__."
                            )
                elif stmt.module == "schr.applications.reproduce_tables":
                    for alias in stmt.names:
                        if alias.name not in ("main", "BenchmarkTableReporter"):
                            raise AssertionError(
                                f"{rel_path}: disallowed CLI import `{alias.name}`."
                            )
                elif stmt.module.startswith("schr."):
                    raise AssertionError(
                        f"{rel_path}: direct internal import `{stmt.module}` is forbidden in tests."
                    )


class TestStandardsConformance(unittest.TestCase):
    """Conformance test suite for Alpha Research Python standards and repo hygiene."""

    def test_package_markers_and_citation_files(self) -> None:
        """Verify py.typed, LICENSE, CITATION.cff, .zenodo.json layout and DOI metadata."""
        root = StandardsConformanceInspector.repo_root()
        legacy_pkg = "a" + "tg"
        self.assertFalse((root / "src" / legacy_pkg).exists())
        self.assertTrue((root / "src" / "schr" / "py.typed").is_file())
        self.assertTrue((root / "CITATION.cff").is_file())
        self.assertTrue((root / ".zenodo.json").is_file())
        license_text = (root / "LICENSE").read_text(encoding="utf-8")
        self.assertIn("Apache License", license_text)
        self.assertIn("Version 2.0, January 2004", license_text)
        self.assertIn("Copyright (c) 2026 Xuanguang Li", license_text)

        reserved_doi = "10.5281/zenodo.25315734"
        for meta_rel in ("CITATION.cff", ".zenodo.json", "README.md", "docs/index.html"):
            meta_text = (root / meta_rel).read_text(encoding="utf-8")
            self.assertIn(reserved_doi, meta_text, f"Missing DOI in {meta_rel}")

    def test_all_python_files_conform_to_ast_standards(self) -> None:
        """Verify import headings, OOP ownership, typing, docstrings, and naming rules."""
        py_files = StandardsConformanceInspector.python_files()
        self.assertGreaterEqual(len(py_files), 10)
        for py_path in py_files:
            text = py_path.read_text(encoding="utf-8")
            lines = text.splitlines()
            tree = ast.parse(text, filename=str(py_path))
            StandardsConformanceInspector.check_module_docstring_and_future(
                py_path, tree, lines
            )
            StandardsConformanceInspector.check_import_headings(py_path, tree, lines)
            StandardsConformanceInspector.check_ast_nodes(py_path, tree, text)
            StandardsConformanceInspector.check_test_import_boundary(py_path, tree)

    def test_metadata_and_results_archives_hygiene(self) -> None:
        """Verify metadata and result JSON/TeX archives carry SCHR schema and zero secrets."""
        root = StandardsConformanceInspector.repo_root()
        drive_path = "/content/" + "drive"
        my_drive = "My" + "Drive"
        mac_home = "/Use" + "rs/"
        hf_tok = "hf_" + "[A-Za-z0-9]{10,}"
        oa_tok = "sk-" + "[A-Za-z0-9]{10,}"
        gg_tok = "AI" + "za[A-Za-z0-9_-]{10,}"
        gh_tok = "ghp_" + "[A-Za-z0-9]{10,}"
        email_pat = r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+"

        forbidden_patterns = (
            re.compile(re.escape(drive_path)),
            re.compile(re.escape(my_drive)),
            re.compile(re.escape(mac_home)),
            re.compile(hf_tok),
            re.compile(oa_tok),
            re.compile(gg_tok),
            re.compile(gh_tok),
            re.compile(email_pat),
            StandardsConformanceInspector.forbidden_legacy_term_pattern(),
        )

        scan_targets: list[Path] = [
            root / ".gitignore",
            root / ".zenodo.json",
            root / "pyproject.toml",
            root / "CITATION.cff",
            root / "README.md",
            root / "requirements.txt",
        ]
        scan_targets.extend(sorted((root / "results").glob("*.json")))
        scan_targets.extend(sorted((root / "results").glob("*.tex")))

        for target in scan_targets:
            content = target.read_text(encoding="utf-8")
            for pattern in forbidden_patterns:
                self.assertIsNone(
                    pattern.search(content),
                    f"Hygiene violation ({pattern.pattern}) in {target.name}",
                )

        master_json: object = json.loads(
            (root / "results" / "schr_master_summary_whitepaper_a100.json").read_text(
                encoding="utf-8"
            )
        )
        self.assertIsInstance(master_json, dict)
        assert isinstance(master_json, dict)
        self.assertEqual(master_json.get("schema_name"), "schr_benchmark_summary")

    def test_notebook_and_manuscript_deliverables_hygiene(self) -> None:
        """Verify whitepaper, Pages HTML, and piecewise notebook pass hygiene checks."""
        root = StandardsConformanceInspector.repo_root()
        legacy_pat = StandardsConformanceInspector.forbidden_legacy_term_pattern()
        drive_path = "/content/" + "drive"
        my_drive = "My" + "Drive"
        mac_home = "/Use" + "rs/"
        path_patterns = (
            re.compile(re.escape(drive_path)),
            re.compile(re.escape(my_drive)),
            re.compile(re.escape(mac_home)),
            legacy_pat,
        )

        nb_path = root / "schr_simplicial_routing_benchmark.ipynb"
        tex_path = root / "paper" / "schr_whitepaper.tex"
        layman_tex = root / "paper" / "schr_layman_guide.tex"
        html_path = root / "docs" / "index.html"
        paper_pdf = root / "paper" / "schr_whitepaper.pdf"
        docs_pdf = root / "docs" / "schr_whitepaper.pdf"
        layman_pdf = root / "paper" / "schr_layman_guide.pdf"
        docs_layman_pdf = root / "docs" / "schr_layman_guide.pdf"

        for doc_file in (nb_path, tex_path, layman_tex, html_path):
            self.assertTrue(doc_file.is_file(), f"Missing deliverable: {doc_file.name}")
            raw_text = doc_file.read_text(encoding="utf-8")
            for pat in path_patterns:
                self.assertIsNone(
                    pat.search(raw_text),
                    f"Forbidden pattern ({pat.pattern}) in {doc_file.name}",
                )

        nb_payload: object = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertIsInstance(nb_payload, dict)
        assert isinstance(nb_payload, dict)
        nb_meta = nb_payload.get("metadata", {})
        self.assertIsInstance(nb_meta, dict)
        assert isinstance(nb_meta, dict)
        self.assertNotIn("widgets", nb_meta)

        cells = nb_payload.get("cells", [])
        self.assertIsInstance(cells, list)
        assert isinstance(cells, list)
        self.assertGreaterEqual(len(cells), 40)
        for idx, cell in enumerate(cells):
            assert isinstance(cell, dict)
            if cell.get("cell_type") == "code":
                source_lines = cell.get("source", [])
                assert isinstance(source_lines, list)
                source_str = "".join(str(line) for line in source_lines)
                self.assertNotIn("\t", source_str, f"Tab in notebook cell {idx}")
                ast.parse(source_str, filename=f"notebook_cell_{idx}")

        self.assertTrue(paper_pdf.is_file())
        self.assertTrue(docs_pdf.is_file())
        pdf_bytes = paper_pdf.read_bytes()
        self.assertLess(len(pdf_bytes), 5 * 1024 * 1024)
        self.assertEqual(pdf_bytes, docs_pdf.read_bytes())

        self.assertTrue(layman_pdf.is_file())
        self.assertTrue(docs_layman_pdf.is_file())
        layman_bytes = layman_pdf.read_bytes()
        self.assertLess(len(layman_bytes), 5 * 1024 * 1024)
        self.assertEqual(layman_bytes, docs_layman_pdf.read_bytes())

        gitignore_text = (root / ".gitignore").read_text(encoding="utf-8")
        for ignore_entry in ("notes/", "*defense_guide*", "*interview_prep*"):
            self.assertIn(ignore_entry, gitignore_text)

        html_text = html_path.read_text(encoding="utf-8")
        expected_pdf_meta = (
            '<meta name="citation_pdf_url" '
            'content="https://lixuanguang.github.io/'
            'spherical_convex_hull_routing/schr_whitepaper.pdf">'
        )
        expected_doi_meta = '<meta name="citation_doi" content="10.5281/zenodo.25315734">'
        self.assertIn(expected_pdf_meta, html_text)
        self.assertIn(expected_doi_meta, html_text)
        self.assertIn("schr_layman_guide.pdf", html_text)
        self.assertIn("In Plain English", html_text)
        self.assertIn("<details", html_text)

        readme_text = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn("In Plain English", readme_text)
        self.assertIn("schr_layman_guide.pdf", readme_text)
        self.assertIn("<details>", readme_text)

        old_placeholder = "xuan" + "guangli/simplicial-convex-hull-routing"
        for url_file in (
            root / "pyproject.toml",
            root / "CITATION.cff",
            root / ".zenodo.json",
            root / "README.md",
            html_path,
        ):
            self.assertNotIn(
                old_placeholder,
                url_file.read_text(encoding="utf-8"),
                f"Placeholder repository slug still present in {url_file.name}",
            )

        venue_terms = (
            "neur" + "ips",
            "ic" + "ml",
            "ic" + "lr",
            "aa" + "ai",
            "cv" + "pr",
            "em" + "nlp",
        )
        venue_pat = re.compile(r"\b(" + "|".join(venue_terms) + r")\b", re.IGNORECASE)
        self.assertIsNone(venue_pat.search(readme_text))
        self.assertIsNone(venue_pat.search(html_text))


if __name__ == "__main__":
    unittest.main()
