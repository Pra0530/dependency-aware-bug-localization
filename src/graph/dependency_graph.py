"""AST and Tree-sitter based module-level dependency graph builder."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Iterable

import networkx as nx
import tree_sitter_python as tspython
from tree_sitter import Language, Parser


PY_LANGUAGE = Language(tspython.language())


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

    @staticmethod
    def _module_candidates(file_paths: Iterable[str]) -> dict[str, str]:
        """Map dotted Python module names to relative file paths."""
        mapping: dict[str, str] = {}
        for fp in file_paths:
            no_ext = fp[:-3] if fp.endswith(".py") else fp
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

    def build_from_ast(self, files: dict[str, str]) -> nx.DiGraph:
        """Parse source files with Python AST and Tree-sitter to build a NetworkX DiGraph."""
        self.graph = nx.DiGraph()
        self.nodes = sorted(files.keys())
        self.edges = []

        for fp in self.nodes:
            self.graph.add_node(fp, is_test=("test" in fp.lower()))

        mod_map = self._module_candidates(self.nodes)
        symbol_to_files: dict[str, list[str]] = {}
        file_calls: dict[str, set[str]] = {}

        for fp, src in files.items():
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
                    target = mod_map.get(node.module)
                    if not target:
                        # Try suffix match for relative or package-prefixed imports
                        for cand, cand_fp in mod_map.items():
                            if cand.endswith(f".{node.module}") or node.module.endswith(cand):
                                target = cand_fp
                                break
                    if target and target != fp:
                        self._add_edge(fp, target, "import", 1.0)
                elif isinstance(node, ast.ClassDef):
                    for base in node.bases:
                        base_name = getattr(base, "id", None) or getattr(base, "attr", None)
                        if base_name and base_name in symbol_to_files:
                            for target in symbol_to_files[base_name]:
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

    def _build_function_graph(self, files: dict[str, str]) -> nx.DiGraph:
        """Build function/method-level dependency graph (file.py::func_name)."""
        self.function_graph = nx.DiGraph()
        self.functions = {}
        name_to_entities: dict[str, list[str]] = {}
        entity_calls: dict[str, set[str]] = {}

        for fp, src in files.items():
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
