"""Hybrid AI bug localizer fusing Semantic Similarity, Dependency Impact, and Historical Risk."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np

from src.encoders.semantic_encoder import TFIDFEncoder, TransformerSemanticEncoder
from src.gnn.graph_ranker import GraphOnlyRanker
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport


@dataclass
class RankedFile:
    """Scored suspect source file with explainable component breakdown."""

    file_path: str
    total_score: float
    semantic_score: float
    dependency_score: float
    historical_score: float
    neighbors: list[str]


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
    """Fuses Semantic Similarity + Dependency Graph Propagation + Historical Risk."""

    def __init__(
        self,
        alpha_sem: float = 0.55,
        beta_dep: float = 0.30,
        gamma_hist: float = 0.15,
        encoder: TransformerSemanticEncoder | None = None,
    ) -> None:
        self.alpha_sem = alpha_sem
        self.beta_dep = beta_dep
        self.gamma_hist = gamma_hist
        self.encoder = encoder or TransformerSemanticEncoder()
        self.graph_ranker = GraphOnlyRanker()

    def score_modules(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        """Compute Hybrid AI Bug Score for every non-test module."""
        all_paths = sorted(files.keys())
        source_paths = [fp for fp in all_paths if "test" not in fp.lower()]
        if not source_paths:
            source_paths = all_paths

        docs = [f"{fp}\n{files[fp]}" for fp in all_paths]
        sem_scores_arr = self.encoder.score_documents(bug_report.full_text(), docs)
        sem_map = {fp: float(sem_scores_arr[i]) for i, fp in enumerate(all_paths)}

        # Boost seed for files explicitly appearing in stack traces
        trace_files = bug_report.extract_stack_trace_files()
        for fp in all_paths:
            if any(tf.endswith(fp) or fp.endswith(tf) for tf in trace_files):
                sem_map[fp] = min(1.0, sem_map[fp] + 0.25)

        dep_map = self.graph_ranker.propagate(dep_graph.graph, all_paths, seed_scores=sem_map)
        hist_map = historical_risk or {}

        ranked: list[RankedFile] = []
        for fp in source_paths:
            s_sem = sem_map.get(fp, 0.0)
            s_dep = dep_map.get(fp, 0.0)
            s_hist = float(hist_map.get(fp, 0.0))
            total = self.alpha_sem * s_sem + self.beta_dep * s_dep + self.gamma_hist * s_hist
            ranked.append(
                RankedFile(
                    file_path=fp,
                    total_score=round(float(total), 6),
                    semantic_score=round(s_sem, 6),
                    dependency_score=round(s_dep, 6),
                    historical_score=round(s_hist, 6),
                    neighbors=dep_graph.get_neighbors(fp),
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
    ) -> list[RankedFile]:
        """Return the top-K suspect files ranked by Hybrid AI Bug Score."""
        return self.score_modules(bug_report, files, dep_graph, historical_risk)[:top_k]


class HybridAI(HybridAILocalizer):
    """Alias subclass matching Slide 18 Class Diagram with compute_score()."""

    def compute_score(
        self,
        bug_report: BugReport,
        files: dict[str, str],
        dep_graph: DependencyGraph,
        historical_risk: dict[str, float] | None = None,
    ) -> list[RankedFile]:
        return self.score_modules(bug_report, files, dep_graph, historical_risk)
