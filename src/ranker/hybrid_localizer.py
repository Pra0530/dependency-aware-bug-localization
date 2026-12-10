"""Hybrid AI bug localizer fusing Semantic Similarity, Dependency Impact, and Historical Risk."""

from __future__ import annotations

import ast
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.encoders.semantic_encoder import TFIDFEncoder, TransformerSemanticEncoder
from src.gnn.graph_ranker import GraphOnlyRanker
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport
from src.ranker.ml_ranker import MLOnlyRanker


@dataclass
class RankedFile:
    """Scored suspect source file with explainable component breakdown."""

    file_path: str
    total_score: float
    semantic_score: float
    dependency_score: float
    historical_score: float
    neighbors: list[str]
    display_name: str = ""
    summary: str = ""
    ml_score: float = 0.0
    sbfl_score: float = 0.0


@dataclass
class RankedFunction:
    """Scored suspect function/method entity (file.py::qualname)."""

    entity_id: str
    file_path: str
    qualname: str
    start_line: int
    end_line: int
    total_score: float
    semantic_score: float
    dependency_score: float
    display_name: str = ""
    summary: str = ""


def _humanize_file_label(file_path: str, source: str = "") -> tuple[str, str]:
    """Generate a plain-English module name and 1-line summary from path and AST docstring."""
    stem = file_path.rsplit("/", 1)[-1].removesuffix(".py")
    if stem == "__init__":
        parent = file_path.rsplit("/", 2)[-2] if "/" in file_path else "Package"
        stem = f"{parent}_package"
    title = stem.replace("_", " ").strip().title()
    summary = ""
    if source:
        try:
            mod = ast.parse(source)
            doc = ast.get_docstring(mod) or ""
            if doc:
                summary = doc.strip().splitlines()[0].strip()[:120]
        except SyntaxError:
            pass
    if not summary:
        summary = f"Python module handling {title.lower()} logic"
    return title, summary


def _humanize_function_label(file_path: str, qualname: str, source_code: str = "") -> tuple[str, str]:
    """Generate a plain-English function name and 1-line summary."""
    file_title, _ = _humanize_file_label(file_path)
    fn_part = qualname.split(".")[-1].replace("_", " ").strip().title()
    cls_part = qualname.split(".")[0] if "." in qualname else ""
    display = f"{fn_part} ({cls_part} in {file_title})" if cls_part else f"{fn_part} (in {file_title})"
    summary = ""
    if source_code:
        for ln in source_code.splitlines()[1:6]:
            stripped = ln.strip().strip('"\'')
            if stripped and not stripped.startswith(("def ", "async ", "@", "#")):
                summary = stripped[:120]
                break
    return display, summary


class LocalizationStrategy(Protocol):
    """Common interface for IRBaseline, GraphOnly, and HybridAI."""

    def compute_score(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
    ) -> list[RankedFile]: ...


class IRBaseline:
    """Keyword-only Information Retrieval baseline (TF-IDF cosine similarity)."""

    def __init__(self) -> None:
        self.encoder = TFIDFEncoder()

    def compute_score(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        source_paths = [fp for fp in sorted(files.keys()) if "test" not in fp.lower()]
        if not source_paths:
            source_paths = sorted(files.keys())
        docs = [f"{fp}\n{files[fp]}" for fp in source_paths]
        sims = self.encoder.score_documents(bug_report.full_text(), docs)

        ranked = [
            RankedFile(
                file_path=fp,
                total_score=round(float(sims[i]), 6),
                semantic_score=round(float(sims[i]), 6),
                dependency_score=0.0,
                historical_score=0.0,
                neighbors=dep_graph.get_neighbors(fp),
            )
            for i, fp in enumerate(source_paths)
        ]
        ranked.sort(key=lambda r: r.total_score, reverse=True)
        return ranked


class GraphOnly:
    """Structural call/import graph ranker without bug-report semantic embeddings."""

    def __init__(self) -> None:
        self.graph_ranker = GraphOnlyRanker()

    def compute_score(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        source_paths = [fp for fp in sorted(files.keys()) if "test" not in fp.lower()]
        if not source_paths:
            source_paths = sorted(files.keys())

        # Seed only from explicit stack trace mentions if present, else uniform
        trace_files = set(bug_report.extract_stack_trace_files())
        seeds = {
            fp: (1.0 if any(tf.endswith(fp) or fp.endswith(tf) for tf in trace_files) else 0.1)
            for fp in files
        }
        prop = self.graph_ranker.propagate(dep_graph.graph, sorted(files.keys()), seed_scores=seeds)

        ranked = [
            RankedFile(
                file_path=fp,
                total_score=round(float(prop.get(fp, 0.0)), 6),
                semantic_score=0.0,
                dependency_score=round(float(prop.get(fp, 0.0)), 6),
                historical_score=0.0,
                neighbors=dep_graph.get_neighbors(fp),
            )
            for fp in source_paths
        ]
        ranked.sort(key=lambda r: r.total_score, reverse=True)
        return ranked


class HybridAILocalizer:
    """Fuses Semantic/Lexical Similarity, GNN Dependency Propagation, ML RandomForest, SBFL, and Historical Risk."""

    def __init__(
        self,
        alpha_sem: float | None = None,
        beta_dep: float | None = None,
        gamma_hist: float | None = None,
        encoder: TransformerSemanticEncoder | None = None,
        delta_ml: float | None = None,
        epsilon_sbfl: float | None = None,
        ml_ranker: MLOnlyRanker | None = None,
    ) -> None:
        self.encoder = encoder or TransformerSemanticEncoder()
        self.lexical_encoder = TFIDFEncoder()
        self.graph_ranker = GraphOnlyRanker()
        self.ml_ranker = ml_ranker or MLOnlyRanker(encoder=self.encoder)
        if alpha_sem is None and beta_dep is None and gamma_hist is None and self.graph_ranker.learned_fusion:
            base_sem, base_dep, base_hist = self.graph_ranker.learned_fusion
            ml_w = 0.14 if delta_ml is None else delta_ml
            scale = max(0.0, 1.0 - ml_w)
            self.alpha_sem = base_sem * scale
            self.beta_dep = base_dep * scale
            self.gamma_hist = base_hist * scale
            self.delta_ml = ml_w
        else:
            self.alpha_sem = 0.58 if alpha_sem is None else alpha_sem
            self.beta_dep = 0.20 if beta_dep is None else beta_dep
            self.gamma_hist = 0.08 if gamma_hist is None else gamma_hist
            self.delta_ml = 0.14 if delta_ml is None else delta_ml
        self.epsilon_sbfl = 0.20 if epsilon_sbfl is None else epsilon_sbfl

    @staticmethod
    def _summarize_code_for_semantic(file_path: str, source: str) -> str:
        """Extract file path, AST class/function definitions, and non-comment code body."""
        defs: list[str] = []
        try:
            tree = ast.parse(source)
            for node in ast.walk(tree):
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    defs.append(node.name)
        except SyntaxError:
            pass
        # Skip leading license/comment lines so Transformer sees real code
        code_lines = [ln for ln in source.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]
        header = f"FILE: {file_path} | SYMBOLS: {' '.join(defs[:40])}"
        return f"{header}\n" + "\n".join(code_lines[:120])

    def score_modules(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
        sbfl_scores: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        """Compute Hybrid AI Bug Score for every non-test module."""
        all_paths = sorted(files.keys())
        source_paths = [fp for fp in all_paths if "test" not in fp.lower()]
        if not source_paths:
            source_paths = all_paths

        sem_docs = [self._summarize_code_for_semantic(fp, files[fp]) for fp in all_paths]
        full_docs = [f"{fp}\n{files[fp]}" for fp in all_paths]
        dense_arr = self.encoder.score_documents(bug_report.full_text(), sem_docs)
        lex_arr = self.lexical_encoder.score_documents(bug_report.full_text(), full_docs)
        # Normalize dense scores relative to repo distribution so signal contrast is preserved
        if len(dense_arr) > 1 and float(np.ptp(dense_arr)) > 1e-6:
            dense_norm = (dense_arr - float(np.min(dense_arr))) / float(np.ptp(dense_arr))
        else:
            dense_norm = dense_arr
        if len(lex_arr) > 1 and float(np.ptp(lex_arr)) > 1e-6:
            lex_norm = (lex_arr - float(np.min(lex_arr))) / float(np.ptp(lex_arr))
        else:
            lex_norm = lex_arr

        dense_map = {fp: float(dense_norm[i]) for i, fp in enumerate(all_paths)}
        lex_map = {fp: float(lex_norm[i]) for i, fp in enumerate(all_paths)}
        sem_map = {
            fp: float(0.60 * dense_norm[i] + 0.40 * lex_norm[i])
            for i, fp in enumerate(all_paths)
        }

        # Boost seed for files explicitly appearing in stack traces
        trace_files = bug_report.extract_stack_trace_files()
        for fp in all_paths:
            if any(tf.endswith(fp) or fp.endswith(tf) for tf in trace_files):
                sem_map[fp] = min(1.0, sem_map[fp] + 0.25)

        dep_map = self.graph_ranker.propagate(dep_graph.graph, all_paths, seed_scores=sem_map)
        hist_map = historical_risk or {}
        sbfl_map = sbfl_scores or {}
        ml_map = self.ml_ranker.predict_file_probabilities(
            files=files,
            dep_graph=dep_graph,
            sem_scores=dense_map,
            lex_scores=lex_map,
            historical_risk=hist_map,
            sbfl_scores=sbfl_map,
        )
        has_sbfl = bool(sbfl_map)

        ranked: list[RankedFile] = []
        for fp in source_paths:
            s_sem = sem_map.get(fp, 0.0)
            s_dep = dep_map.get(fp, 0.0)
            s_ml = ml_map.get(fp, 0.0)
            s_hist = float(hist_map.get(fp, 0.0))
            s_sbfl = float(sbfl_map.get(fp, 0.0))
            base_total = (
                self.alpha_sem * s_sem
                + self.beta_dep * s_dep
                + self.delta_ml * s_ml
                + self.gamma_hist * s_hist
            )
            if has_sbfl:
                total = (1.0 - self.epsilon_sbfl) * base_total + self.epsilon_sbfl * s_sbfl
            else:
                total = base_total
            d_name, d_sum = _humanize_file_label(fp, files.get(fp, ""))
            ranked.append(
                RankedFile(
                    file_path=fp,
                    total_score=round(float(total), 6),
                    semantic_score=round(s_sem, 6),
                    dependency_score=round(s_dep, 6),
                    historical_score=round(s_hist, 6),
                    neighbors=dep_graph.get_neighbors(fp),
                    display_name=d_name,
                    summary=d_sum,
                    ml_score=round(s_ml, 6),
                    sbfl_score=round(s_sbfl, 6),
                )
            )
        ranked.sort(key=lambda r: r.total_score, reverse=True)
        return ranked

    def rank_files(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
        top_k: int = 10,
        sbfl_scores: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        """Return the top-K suspect files ranked by Hybrid AI Bug Score."""
        return self.score_modules(
            bug_report, files, dep_graph, historical_risk, sbfl_scores=sbfl_scores
        )[:top_k]

    def rank_functions(
        self,
        bug_report: BugReport,
        dep_graph: DependencyGraph,
        top_k: int = 10,
    ) -> list[RankedFunction]:
        """Rank function/method entities (file.py::qualname) using semantic + function-graph GCN."""
        entities = [
            ent for ent in dep_graph.functions.values() if "test" not in ent.file_path.lower()
        ]
        if not entities:
            entities = list(dep_graph.functions.values())
        if not entities:
            return []

        entity_ids = [e.entity_id for e in entities]
        docs = [f"{e.entity_id}\n{e.source_code}" for e in entities]
        dense_arr = self.encoder.score_documents(bug_report.full_text(), docs)
        lex_arr = self.lexical_encoder.score_documents(bug_report.full_text(), docs)
        if len(dense_arr) > 1 and float(np.ptp(dense_arr)) > 1e-6:
            dense_arr = (dense_arr - float(np.min(dense_arr))) / float(np.ptp(dense_arr))
        if len(lex_arr) > 1 and float(np.ptp(lex_arr)) > 1e-6:
            lex_arr = (lex_arr - float(np.min(lex_arr))) / float(np.ptp(lex_arr))

        sem_map = {
            eid: float(0.60 * dense_arr[i] + 0.40 * lex_arr[i])
            for i, eid in enumerate(entity_ids)
        }
        dep_map = self.graph_ranker.propagate(dep_graph.function_graph, entity_ids, seed_scores=sem_map)

        ranked: list[RankedFunction] = []
        for ent in entities:
            s_sem = sem_map.get(ent.entity_id, 0.0)
            s_dep = dep_map.get(ent.entity_id, 0.0)
            total = 0.72 * s_sem + 0.28 * s_dep
            f_name, f_sum = _humanize_function_label(ent.file_path, ent.qualname, ent.source_code)
            ranked.append(
                RankedFunction(
                    entity_id=ent.entity_id,
                    file_path=ent.file_path,
                    qualname=ent.qualname,
                    start_line=ent.start_line,
                    end_line=ent.end_line,
                    total_score=round(float(total), 6),
                    semantic_score=round(s_sem, 6),
                    dependency_score=round(s_dep, 6),
                    display_name=f_name,
                    summary=f_sum,
                )
            )
        ranked.sort(key=lambda r: r.total_score, reverse=True)
        return ranked[:top_k]


class HybridAI(HybridAILocalizer):
    """Alias subclass matching Slide 18 Class Diagram with compute_score()."""

    def compute_score(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
        sbfl_scores: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        return self.score_modules(
            bug_report, files, dep_graph, historical_risk, sbfl_scores=sbfl_scores
        )
