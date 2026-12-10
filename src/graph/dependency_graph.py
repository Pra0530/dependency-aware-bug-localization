"""AST and Tree-sitter based multi-language module-level dependency graph builder."""

from __future__ import annotations

import ast
import posixpath
import re
from dataclasses import dataclass
from pathlib import PurePosixPath
from typing import Iterable

import networkx as nx
import tree_sitter_java as tsjava
import tree_sitter_python as tspython
from tree_sitter import Language, Parser


PY_LANGUAGE = Language(tspython.language())
JAVA_LANGUAGE = Language(tsjava.language())

try:
    import tree_sitter_javascript as tsjavascript  # type: ignore[import-not-found]

    JS_LANGUAGE: Language | None = Language(tsjavascript.language())
except Exception:
    JS_LANGUAGE = None

JS_TS_EXTENSIONS = (".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs")
HTML_EXTENSIONS = (".html", ".htm")
CSS_EXTENSIONS = (".css",)

JS_IMPORT_RE = re.compile(
    r"""(?:import\s+(?:[\s\S]*?\s+from\s+)?|export\s+[\s\S]*?\s+from\s+|import\s*\(|require\s*\()\s*['"]([^'"]+)['"]"""
)
HTML_SRC_RE = re.compile(r"""<script\b[^>]*\bsrc\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE)
HTML_LINK_RE = re.compile(r"""<link\b[^>]*\bhref\s*=\s*['"]([^'"]+)['"]""", re.IGNORECASE)
HTML_INLINE_SCRIPT_RE = re.compile(r"<script\b[^>]*>([\s\S]*?)</script>", re.IGNORECASE)
CSS_IMPORT_RE = re.compile(r"""@import\s+(?:url\(\s*)?['"]([^'"]+)['"]\s*\)?""", re.IGNORECASE)

JS_FUNC_DEF_RE = re.compile(
    r"""(?:^|[;\s])(?:export\s+(?:default\s+)?)?(?:async\s+)?function\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*\("""
)
JS_CLASS_DEF_RE = re.compile(
    r"""(?:^|[;\s])(?:export\s+(?:default\s+)?)?class\s+([A-Za-z_$][A-Za-z0-9_$]*)\b"""
)
JS_ARROW_DEF_RE = re.compile(
    r"""(?:^|[;\s])(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>"""
)
JS_VAR_FUNC_RE = re.compile(
    r"""(?:^|[;\s])(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s+)?function\b"""
)
JS_CALL_RE = re.compile(r"""(?<![.\w$])(?:[A-Za-z_$][A-Za-z0-9_$]*\.)*([A-Za-z_$][A-Za-z0-9_$]*)\s*\(""")
JS_KEYWORDS = {
    "if",
    "else",
    "for",
    "while",
    "do",
    "switch",
    "case",
    "catch",
    "finally",
    "try",
    "function",
    "return",
    "typeof",
    "instanceof",
    "new",
    "import",
    "export",
    "require",
    "super",
    "await",
    "throw",
    "delete",
    "void",
    "yield",
    "class",
}


@dataclass(frozen=True)
class CallImportEdge:
    """Directed structural dependency edge between two Python modules or functions."""

    source: str
    target: str
    edge_type: str  # "import", "call", "inherit", "contains"
    weight: float = 1.0


@dataclass(frozen=True)
class FunctionEntity:
    """Function or method node extracted via AST for function-level localization."""

    entity_id: str  # e.g. "sample_repo/token_validator.py::verify_token_signature"
    file_path: str
    qualname: str
    source_code: str
    start_line: int
    end_line: int


class DependencyGraph:
    """Builds and queries file-level and function-level dependency graphs using AST, Tree-sitter, and NetworkX."""

    def __init__(self) -> None:
        self.graph: nx.DiGraph = nx.DiGraph()
        self.function_graph: nx.DiGraph = nx.DiGraph()
        self.nodes: list[str] = []
        self.edges: list[CallImportEdge] = []
        self.functions: dict[str, FunctionEntity] = {}
        self._parser = Parser(PY_LANGUAGE)
        self._java_parser = Parser(JAVA_LANGUAGE)

    @staticmethod
    def _module_candidates(file_paths: Iterable[str]) -> dict[str, str]:
        """Map dotted Python/Java module names to relative file paths."""
        mapping: dict[str, str] = {}
        for fp in file_paths:
            if fp.endswith(".py"):
                no_ext = fp[:-3]
            elif fp.endswith(".java"):
                no_ext = fp[:-5]
            else:
                no_ext = fp
            dotted = no_ext.replace("/", ".")
            mapping[dotted] = fp
            if dotted.endswith(".__init__"):
                mapping[dotted[: -len(".__init__")]] = fp
            # Also map short basename without extension for relative/local imports
            short = dotted.split(".")[-1]
            mapping.setdefault(short, fp)
        return mapping

    def _extract_symbols_tree_sitter(self, source: str) -> tuple[set[str], set[str]]:
        """Use Tree-sitter Python grammar to extract defined classes/functions and call names."""
        tree = self._parser.parse(source.encode("utf-8", errors="ignore"))
        defined: set[str] = set()
        called: set[str] = set()

        def walk(node: object) -> None:
            ntype = getattr(node, "type", "")
            if ntype in ("function_definition", "class_definition"):
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                if name_node is not None:
                    defined.add(name_node.text.decode("utf-8", errors="ignore"))
            elif ntype == "call":
                fn_node = node.child_by_field_name("function")  # type: ignore[attr-defined]
                if fn_node is not None:
                    raw = fn_node.text.decode("utf-8", errors="ignore")
                    called.add(raw.split(".")[-1])
            for child in getattr(node, "children", []):
                walk(child)

        walk(tree.root_node)
        return defined, called

    def _extract_java_symbols(
        self, source: str
    ) -> tuple[list[str], set[str], set[str], set[str]]:
        """Use Tree-sitter Java grammar to extract imports, defined classes/methods, calls, and superclasses."""
        tree = self._java_parser.parse(source.encode("utf-8", errors="ignore"))
        imports: list[str] = []
        defined: set[str] = set()
        called: set[str] = set()
        superclasses: set[str] = set()

        def walk(node: object) -> None:
            ntype = getattr(node, "type", "")
            if ntype == "import_declaration":
                for child in getattr(node, "children", []):
                    ctype = getattr(child, "type", "")
                    if ctype in ("scoped_identifier", "identifier"):
                        imports.append(child.text.decode("utf-8", errors="ignore"))
                        break
            elif ntype == "class_declaration":
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                if name_node is not None:
                    defined.add(name_node.text.decode("utf-8", errors="ignore"))
                sc_node = node.child_by_field_name("superclass")  # type: ignore[attr-defined]
                if sc_node is not None:
                    for child in getattr(sc_node, "children", []):
                        if getattr(child, "type", "") in ("type_identifier", "identifier"):
                            superclasses.add(child.text.decode("utf-8", errors="ignore"))
                            break
            elif ntype == "method_declaration":
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                if name_node is not None:
                    defined.add(name_node.text.decode("utf-8", errors="ignore"))
            elif ntype == "method_invocation":
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                if name_node is not None:
                    called.add(name_node.text.decode("utf-8", errors="ignore"))
            for child in getattr(node, "children", []):
                walk(child)

        walk(tree.root_node)
        return imports, defined, called, superclasses

    def _resolve_import_target(self, imp_name: str, mod_map: dict[str, str]) -> str | None:
        """Resolve an import path to a repository file path via exact or suffix match."""
        target = mod_map.get(imp_name)
        if target:
            return target
        for cand, cand_fp in mod_map.items():
            if cand.endswith(f".{imp_name}") or imp_name.endswith(f".{cand}"):
                return cand_fp
        return mod_map.get(imp_name.split(".")[-1])

    @staticmethod
    def _resolve_web_import(source_file: str, raw_spec: str, all_files: set[str]) -> str | None:
        """Resolve a relative or root-relative JS/TS/HTML/CSS import path to a repo file."""
        spec = raw_spec.split("?", 1)[0].split("#", 1)[0].strip()
        if not spec or spec.startswith(("http://", "https://", "//", "data:", "mailto:")):
            return None

        if spec.startswith("/"):
            base_candidates = [posixpath.normpath(spec.lstrip("/"))]
        else:
            parent = PurePosixPath(source_file).parent.as_posix()
            joined = spec if parent in ("", ".") else f"{parent}/{spec}"
            base_candidates = [posixpath.normpath(joined)]
            if not spec.startswith("."):
                base_candidates.append(posixpath.normpath(spec))

        probe_exts = ("", ".js", ".jsx", ".ts", ".tsx", ".mjs", ".cjs", ".css", ".html")
        index_suffixes = ("/index.js", "/index.jsx", "/index.ts", "/index.tsx")
        for base in base_candidates:
            for ext in probe_exts:
                cand = f"{base}{ext}" if ext and not base.endswith(ext) else base
                if cand in all_files:
                    return cand
            for idx in index_suffixes:
                cand = f"{base}{idx}"
                if cand in all_files:
                    return cand

        # Fallback: unique suffix match for bundler aliases (e.g. @/utils/foo)
        clean_spec = spec.lstrip("@/").lstrip("~/")
        matches = [fp for fp in all_files if fp.endswith(clean_spec) or any(fp.endswith(f"{clean_spec}{e}") for e in probe_exts[1:])]
        if len(matches) == 1:
            return matches[0]
        return None

    @staticmethod
    def _strip_js_comments(source: str) -> str:
        """Remove JS/TS line and block comments for cleaner regex extraction."""
        no_block = re.sub(r"/\*[\s\S]*?\*/", "", source)
        return re.sub(r"//[^\n]*", "", no_block)

    def _extract_js_ts_symbols(self, source: str) -> tuple[list[str], set[str], set[str]]:
        """Extract imports, defined functions/classes, and calls from JS/JSX/TS/TSX."""
        cleaned = self._strip_js_comments(source)
        imports = JS_IMPORT_RE.findall(cleaned)
        defined: set[str] = set()
        for pattern in (JS_FUNC_DEF_RE, JS_CLASS_DEF_RE, JS_ARROW_DEF_RE, JS_VAR_FUNC_RE):
            defined.update(pattern.findall(cleaned))

        called: set[str] = {
            name for name in JS_CALL_RE.findall(cleaned) if name not in JS_KEYWORDS
        }
        return imports, defined, called

    def _extract_html_symbols(self, source: str) -> tuple[list[str], set[str]]:
        """Extract script src / link href references and inline script calls from HTML."""
        refs = HTML_SRC_RE.findall(source) + HTML_LINK_RE.findall(source)
        called: set[str] = set()
        for inline in HTML_INLINE_SCRIPT_RE.findall(source):
            _, _, inline_calls = self._extract_js_ts_symbols(inline)
            called.update(inline_calls)
        return refs, called

    def build_dependency_graph(self, files: dict[str, str]) -> nx.DiGraph:
        """Build a multi-language dependency graph across Python, Java, JS/TS, HTML, and CSS files."""
        return self.build_from_ast(files)

    def build_from_ast(self, files: dict[str, str]) -> nx.DiGraph:
        """Parse multi-language source files to build a NetworkX DiGraph."""
        self.graph = nx.DiGraph()
        self.nodes = sorted(files.keys())
        self.edges = []

        for fp in self.nodes:
            self.graph.add_node(fp, is_test=("test" in fp.lower() or "spec" in fp.lower()))

        all_files_set = set(self.nodes)
        mod_map = self._module_candidates(self.nodes)
        symbol_to_files: dict[str, list[str]] = {}
        file_calls: dict[str, set[str]] = {}
        java_superclasses: dict[str, set[str]] = {}

        for fp, src in files.items():
            lower_fp = fp.lower()
            if lower_fp.endswith(".java"):
                imports, defined, called, superclasses = self._extract_java_symbols(src)
                file_calls[fp] = called
                java_superclasses[fp] = superclasses
                for sym in defined:
                    symbol_to_files.setdefault(sym, []).append(fp)
                for imp in imports:
                    target = self._resolve_import_target(imp, mod_map)
                    if target and target != fp:
                        self._add_edge(fp, target, "import", 1.0)
                continue

            if lower_fp.endswith(JS_TS_EXTENSIONS):
                imports, defined, called = self._extract_js_ts_symbols(src)
                file_calls[fp] = called
                for sym in defined:
                    symbol_to_files.setdefault(sym, []).append(fp)
                for imp in imports:
                    target = self._resolve_web_import(fp, imp, all_files_set)
                    if target and target != fp:
                        self._add_edge(fp, target, "import", 1.0)
                continue

            if lower_fp.endswith(HTML_EXTENSIONS):
                refs, called = self._extract_html_symbols(src)
                file_calls[fp] = called
                for ref in refs:
                    target = self._resolve_web_import(fp, ref, all_files_set)
                    if target and target != fp:
                        self._add_edge(fp, target, "import", 1.0)
                continue

            if lower_fp.endswith(CSS_EXTENSIONS):
                for imp in CSS_IMPORT_RE.findall(src):
                    target = self._resolve_web_import(fp, imp, all_files_set)
                    if target and target != fp:
                        self._add_edge(fp, target, "import", 1.0)
                continue

            defined, called = self._extract_symbols_tree_sitter(src)
            file_calls[fp] = called
            for sym in defined:
                symbol_to_files.setdefault(sym, []).append(fp)

            # Parse imports and class inheritance cleanly via Python AST
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue

            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        target = mod_map.get(alias.name)
                        if target and target != fp:
                            self._add_edge(fp, target, "import", 1.0)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    target = self._resolve_import_target(node.module, mod_map)
                    if target and target != fp:
                        self._add_edge(fp, target, "import", 1.0)
                elif isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        base_name = getattr(base, "id", None) or getattr(base, "attr", None)
                        if base_name and base_name in symbol_to_files:
                            for target in symbol_to_files[base_name]:
                                if target != fp:
                                    self._add_edge(fp, target, "inherit", 0.9)

        for fp, superclasses in java_superclasses.items():
            for base_name in superclasses:
                for target in symbol_to_files.get(base_name, []):
                    if target != fp:
                        self._add_edge(fp, target, "inherit", 0.9)

        # Add call-graph edges where a file invokes symbols defined in another file
        for fp, called in file_calls.items():
            for sym in called:
                for target in symbol_to_files.get(sym, []):
                    if target != fp:
                        self._add_edge(fp, target, "call", 0.7)

        self._build_function_graph(files)
        return self.graph

    def _extract_java_functions(
        self,
        fp: str,
        src: str,
        name_to_entities: dict[str, list[str]],
        entity_calls: dict[str, set[str]],
    ) -> None:
        """Extract Java Class.method entities and their method_invocation targets."""
        lines = src.splitlines()
        tree = self._java_parser.parse(src.encode("utf-8", errors="ignore"))

        def _collect_invocations(node: object, calls: set[str]) -> None:
            if getattr(node, "type", "") == "method_invocation":
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                if name_node is not None:
                    calls.add(name_node.text.decode("utf-8", errors="ignore"))
            for child in getattr(node, "children", []):
                _collect_invocations(child, calls)

        def _visit(node: object, class_prefix: str = "") -> None:
            ntype = getattr(node, "type", "")
            if ntype == "class_declaration":
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                cname = name_node.text.decode("utf-8", errors="ignore") if name_node is not None else ""
                prefix = f"{class_prefix}.{cname}" if (class_prefix and cname) else (cname or class_prefix)
                for child in getattr(node, "children", []):
                    _visit(child, prefix)
            elif ntype == "method_declaration":
                name_node = node.child_by_field_name("name")  # type: ignore[attr-defined]
                if name_node is not None:
                    mname = name_node.text.decode("utf-8", errors="ignore")
                    qual = f"{class_prefix}.{mname}" if class_prefix else mname
                    eid = f"{fp}::{qual}"
                    start = max(1, node.start_point[0] + 1)  # type: ignore[attr-defined]
                    end = max(start, node.end_point[0] + 1)  # type: ignore[attr-defined]
                    snippet = "\n".join(lines[start - 1 : min(end, start + 60)])
                    self.functions[eid] = FunctionEntity(
                        entity_id=eid,
                        file_path=fp,
                        qualname=qual,
                        source_code=snippet,
                        start_line=start,
                        end_line=end,
                    )
                    self.function_graph.add_node(eid, file_path=fp, qualname=qual)
                    name_to_entities.setdefault(mname, []).append(eid)

                    calls: set[str] = set()
                    _collect_invocations(node, calls)
                    entity_calls[eid] = calls
            else:
                for child in getattr(node, "children", []):
                    _visit(child, class_prefix)

        _visit(tree.root_node)

    def _extract_js_ts_functions(
        self,
        fp: str,
        src: str,
        name_to_entities: dict[str, list[str]],
        entity_calls: dict[str, set[str]],
    ) -> None:
        """Extract JS/TS function entities and heuristic call targets."""
        lines = src.splitlines()
        for idx, line in enumerate(lines, start=1):
            fname = None
            for pattern in (JS_FUNC_DEF_RE, JS_ARROW_DEF_RE, JS_VAR_FUNC_RE):
                match = pattern.search(line)
                if match:
                    fname = match.group(1)
                    break
            if not fname:
                continue

            end = min(len(lines), idx + 30)
            snippet = "\n".join(lines[idx - 1 : end])
            eid = f"{fp}::{fname}"
            self.functions[eid] = FunctionEntity(
                entity_id=eid,
                file_path=fp,
                qualname=fname,
                source_code=snippet,
                start_line=idx,
                end_line=end,
            )
            self.function_graph.add_node(eid, file_path=fp, qualname=fname)
            name_to_entities.setdefault(fname, []).append(eid)
            calls = {c for c in JS_CALL_RE.findall(snippet) if c not in JS_KEYWORDS and c != fname}
            entity_calls[eid] = calls

    def _build_function_graph(self, files: dict[str, str]) -> nx.DiGraph:
        """Build function/method-level dependency graph (file.py::func_name or file.java::Class.method)."""
        self.function_graph = nx.DiGraph()
        self.functions = {}
        name_to_entities: dict[str, list[str]] = {}
        entity_calls: dict[str, set[str]] = {}

        for fp, src in files.items():
            lower_fp = fp.lower()
            if lower_fp.endswith(".java"):
                self._extract_java_functions(fp, src, name_to_entities, entity_calls)
                continue
            if lower_fp.endswith(JS_TS_EXTENSIONS):
                self._extract_js_ts_functions(fp, src, name_to_entities, entity_calls)
                continue
            if lower_fp.endswith(HTML_EXTENSIONS + CSS_EXTENSIONS):
                continue

            lines = src.splitlines()
            try:
                tree = ast.parse(src)
            except SyntaxError:
                continue

            def _visit_fn(node: ast.AST, class_prefix: str = "") -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    qual = f"{class_prefix}.{node.name}" if class_prefix else node.name
                    eid = f"{fp}::{qual}"
                    start = max(1, getattr(node, "lineno", 1))
                    end = max(start, getattr(node, "end_lineno", start))
                    snippet = "\n".join(lines[start - 1 : min(end, start + 60)])
                    self.functions[eid] = FunctionEntity(
                        entity_id=eid,
                        file_path=fp,
                        qualname=qual,
                        source_code=snippet,
                        start_line=start,
                        end_line=end,
                    )
                    self.function_graph.add_node(eid, file_path=fp, qualname=qual)
                    name_to_entities.setdefault(node.name, []).append(eid)

                    calls: set[str] = set()
                    for sub in ast.walk(node):
                        if isinstance(sub, ast.Call):
                            fn_name = getattr(sub.func, "id", None) or getattr(sub.func, "attr", None)
                            if fn_name:
                                calls.add(fn_name)
                    entity_calls[eid] = calls
                elif isinstance(node, ast.ClassDef):
                    prefix = f"{class_prefix}.{node.name}" if class_prefix else node.name
                    for child in node.body:
                        _visit_fn(child, prefix)

            for top in tree.body:
                _visit_fn(top)

        for eid, calls in entity_calls.items():
            for fn_name in calls:
                for target_eid in name_to_entities.get(fn_name, []):
                    if target_eid != eid:
                        self.function_graph.add_edge(eid, target_eid, weight=1.0, edge_type="call")
        return self.function_graph

    def get_file_functions(self, file_path: str) -> list[FunctionEntity]:
        """Return all extracted FunctionEntity objects belonging to a file."""
        return [ent for ent in self.functions.values() if ent.file_path == file_path]

    def _add_edge(self, src: str, dst: str, edge_type: str, weight: float) -> None:
        if self.graph.has_edge(src, dst):
            existing = self.graph[src][dst]
            existing["weight"] = max(existing.get("weight", 0.0), weight)
            types = existing.setdefault("types", set())
            types.add(edge_type)
        else:
            self.graph.add_edge(src, dst, weight=weight, edge_type=edge_type, types={edge_type})
            self.edges.append(CallImportEdge(source=src, target=dst, edge_type=edge_type, weight=weight))

    def get_neighbors(self, module_path: str, direction: str = "both") -> list[str]:
        """Return upstream/downstream neighbor modules for a given file."""
        if module_path not in self.graph:
            return []
        neighbors: set[str] = set()
        if direction in ("out", "both"):
            neighbors.update(self.graph.successors(module_path))
        if direction in ("in", "both"):
            neighbors.update(self.graph.predecessors(module_path))
        return sorted(neighbors)

    def pagerank_scores(self) -> dict[str, float]:
        """Compute normalized PageRank structural importance for all modules."""
        if not self.graph.nodes:
            return {}
        try:
            pr = nx.pagerank(self.graph, weight="weight")
        except Exception:
            pr = {n: 1.0 / len(self.graph.nodes) for n in self.graph.nodes}
        max_v = max(pr.values(), default=1.0)
        return {k: (v / max_v if max_v > 0 else 0.0) for k, v in pr.items()}
