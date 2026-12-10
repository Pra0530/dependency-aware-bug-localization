"""Impact-driven testcase selector and prioritizer using DependencyGraph."""

from __future__ import annotations

from dataclasses import dataclass

import networkx as nx

from src.graph.dependency_graph import DependencyGraph
from src.ranker.hybrid_localizer import RankedFile


@dataclass
class RecommendedTest:
    """Prioritized test file with risk score and dependency justification."""

    test_file: str
    priority_score: float
    impacted_by: list[str]
    hop_distance: int


class TestRecommender:
    """Traces dependency-impacted testcases and prioritizes them for CI."""

    __test__ = False

    def __init__(self, test_suite: list[str] | None = None) -> None:
        self.test_suite: list[str] = test_suite or []
        self.impact_map: dict[str, list[str]] = {}

    @staticmethod
    def is_test_file(path: str) -> bool:
        """Identify Python test modules by naming convention."""
        name = path.rsplit("/", 1)[-1].lower()
        return name.startswith("test_") or name.endswith("_test.py") or "/tests/" in f"/{path.lower()}"

    def discover_tests(self, files: dict[str, str]) -> list[str]:
        """Populate test_suite from repository file paths."""
        self.test_suite = sorted(fp for fp in files if self.is_test_file(fp))
        return self.test_suite

    def trace_impacted(
        self,
        suspect_files: list[str],
        dep_graph: DependencyGraph,
        max_hops: int = 3,
    ) -> dict[str, tuple[list[str], int]]:
        """Find all test files reachable from suspect files via dependency edges (reverse edges)."""
        if not self.test_suite:
            self.test_suite = sorted(fp for fp in dep_graph.nodes if self.is_test_file(fp))

        # Test files import/call source files, so we traverse predecessors (reverse graph)
        rev_graph = dep_graph.graph.reverse(copy=False)
        impacted: dict[str, tuple[list[str], int]] = {}
        self.impact_map = {}

        for test_fp in self.test_suite:
            self.impact_map[test_fp] = []

        for suspect in suspect_files:
            if suspect not in rev_graph:
                continue
            lengths = nx.single_source_shortest_path_length(rev_graph, suspect, cutoff=max_hops)
            for node, dist in lengths.items():
                if node in self.impact_map:
                    self.impact_map[node].append(suspect)
                    prev = impacted.get(node)
                    if prev is None:
                        impacted[node] = ([suspect], dist)
                    else:
                        sources, best_dist = prev
                        if suspect not in sources:
                            sources.append(suspect)
                        impacted[node] = (sources, min(best_dist, dist))
        return impacted

    def prioritize_tests(
        self,
        ranked_files: list[RankedFile],
        dep_graph: DependencyGraph,
        top_k_files: int = 5,
        max_hops: int = 1,
    ) -> tuple[list[RecommendedTest], float]:
        """Prioritize impacted testcases (1-hop direct, 2-hop fallback) and compute Test Reduction Rate."""
        if not self.test_suite:
            self.test_suite = sorted(fp for fp in dep_graph.nodes if self.is_test_file(fp))

        top_suspects = ranked_files[:top_k_files]
        score_lookup = {r.file_path: r.total_score for r in top_suspects}
        impacted = self.trace_impacted([r.file_path for r in top_suspects], dep_graph, max_hops=max_hops)
        if not impacted and max_hops < 2:
            impacted = self.trace_impacted([r.file_path for r in top_suspects], dep_graph, max_hops=2)

        recommendations: list[RecommendedTest] = []
        for test_fp, (sources, dist) in impacted.items():
            best_src_score = max((score_lookup.get(s, 0.0) for s in sources), default=0.0)
            decay = 1.0 / (1.0 + 0.35 * max(dist - 1, 0))
            breadth_bonus = 0.05 * (len(sources) - 1)
            priority = round(min(1.0, best_src_score * decay + breadth_bonus), 6)
            recommendations.append(
                RecommendedTest(
                    test_file=test_fp,
                    priority_score=priority,
                    impacted_by=sources,
                    hop_distance=dist,
                )
            )

        recommendations.sort(key=lambda t: t.priority_score, reverse=True)
        total_tests = len(self.test_suite)
        reduction_rate = (
            round((total_tests - len(recommendations)) / total_tests, 4) if total_tests > 0 else 0.0
        )
        return recommendations, max(0.0, reduction_rate)
