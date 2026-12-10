"""Unit tests for multi-language ingestion, dataset loaders, and dependency graph."""

from __future__ import annotations

import json
from pathlib import Path

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.download_dataset import (
    _clean_rows,
    _parse_args,
    extract_files_from_patch,
    load_loc_bench,
)
from src.ingestion.repo_loader import load_python_files, load_source_files


def test_extract_files_from_patch_multi_extension():
    patch = "\n".join(
        [
            "diff --git a/src/app.py b/src/app.py",
            "--- a/src/app.py",
            "+++ b/src/app.py",
            "diff --git a/web/index.html b/web/index.html",
            "--- a/web/index.html",
            "+++ b/web/index.html",
            "diff --git a/web/styles.css b/web/styles.css",
            "--- a/web/styles.css",
            "+++ b/web/styles.css",
            "diff --git a/web/main.js b/web/main.js",
            "--- a/web/main.js",
            "+++ b/web/main.js",
            "diff --git a/web/App.jsx b/web/App.jsx",
            "--- a/web/App.jsx",
            "+++ b/web/App.jsx",
            "diff --git a/web/api.ts b/web/api.ts",
            "--- a/web/api.ts",
            "+++ b/web/api.ts",
            "diff --git a/web/Widget.tsx b/web/Widget.tsx",
            "--- a/web/Widget.tsx",
            "+++ b/web/Widget.tsx",
            "--- /dev/null",
            "+++ b/web/new_file.ts",
        ]
    )
    files = extract_files_from_patch(patch)
    assert files == [
        "src/app.py",
        "web/App.jsx",
        "web/Widget.tsx",
        "web/api.ts",
        "web/index.html",
        "web/main.js",
        "web/new_file.ts",
        "web/styles.css",
    ]


def test_loc_bench_preserves_function_fields_and_cli_args(tmp_path: Path, monkeypatch):
    fake_rows = [
        {
            "instance_id": "loc-1",
            "repo": "example/web-app",
            "base_commit": "abc123",
            "problem_statement": "Fix button handler in App.tsx",
            "patch": "--- a/src/App.tsx\n+++ b/src/App.tsx\n@@ -1 +1 @@\n-old\n+new",
            "edit_functions": ["src/App.tsx::handleClick"],
            "added_functions": ["src/App.tsx::validateInput"],
        }
    ]
    monkeypatch.setattr(
        "src.ingestion.download_dataset._load_hf_rows",
        lambda hf_name, split="test", max_rows=None: fake_rows[:max_rows] if max_rows else fake_rows,
    )
    summary = load_loc_bench(output_dir=tmp_path, max_rows=1)
    assert summary["total_clean"] == 1
    cleaned = json.loads((tmp_path / "loc_bench_clean.json").read_text(encoding="utf-8"))
    assert cleaned[0]["ground_truth_files"] == ["src/App.tsx"]
    assert cleaned[0]["edit_functions"] == ["src/App.tsx::handleClick"]
    assert cleaned[0]["added_functions"] == ["src/App.tsx::validateInput"]

    # Also verify _clean_rows works for multimodal/polybench style patches
    mm_summary = _clean_rows(fake_rows, "SWE-bench/SWE-bench_Multimodal", "mm", tmp_path)
    assert mm_summary["total_clean"] == 1

    args = _parse_args(["--dataset", "swe_polybench", "--max-rows", "25"])
    assert args.dataset == "swe_polybench"
    assert args.max_rows == 25


def test_load_source_files_multi_language(tmp_path: Path):
    (tmp_path / "index.html").write_text('<script src="./src/main.js"></script>', encoding="utf-8")
    (tmp_path / "styles.css").write_text("body { color: #111; }", encoding="utf-8")
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.js").write_text("import { fetchUser } from './api';", encoding="utf-8")
    (tmp_path / "src" / "api.ts").write_text("export function fetchUser() {}", encoding="utf-8")
    (tmp_path / "backend.py").write_text("def health(): return True\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "ignored.js").write_text("export const x = 1;", encoding="utf-8")

    files = load_source_files(tmp_path)
    assert set(files.keys()) == {
        "backend.py",
        "index.html",
        "src/api.ts",
        "src/main.js",
        "styles.css",
    }

    py_only = load_python_files(tmp_path)
    assert list(py_only.keys()) == ["backend.py"]


def test_dependency_graph_across_html_js_ts_and_py():
    files = {
        "index.html": (
            '<html><head><link rel="stylesheet" href="./styles.css"></head>'
            '<body><script src="./src/main.js"></script></body></html>'
        ),
        "styles.css": "body { margin: 0; }",
        "src/main.js": (
            "import { fetchUser } from './api';\n"
            "const helper = require('./legacy');\n"
            "export function initApp() {\n"
            "  return fetchUser();\n"
            "}\n"
        ),
        "src/api.ts": (
            "export function fetchUser(id: string) {\n"
            "  return { id };\n"
            "}\n"
        ),
        "src/legacy.js": "function legacyHelper() { return 1; }\n",
        "server/app.py": "from server.auth import verify_user\n\ndef handle():\n    return verify_user()\n",
        "server/auth.py": "def verify_user():\n    return True\n",
    }

    dg = DependencyGraph()
    graph = dg.build_dependency_graph(files)

    assert graph.has_edge("index.html", "src/main.js")
    assert graph.has_edge("index.html", "styles.css")
    assert graph.has_edge("src/main.js", "src/api.ts")
    assert graph.has_edge("src/main.js", "src/legacy.js")
    assert graph.has_edge("server/app.py", "server/auth.py")

    assert "src/main.js::initApp" in dg.functions
    assert "src/api.ts::fetchUser" in dg.functions
    assert dg.function_graph.has_edge("src/main.js::initApp", "src/api.ts::fetchUser")
    assert dg.function_graph.has_edge("server/app.py::handle", "server/auth.py::verify_user")
