"""Unit tests for Phase 3: IRBaseline, GraphOnly, and HybridAILocalizer."""

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files
from src.ranker.hybrid_localizer import GraphOnly, HybridAI, IRBaseline


def test_localization_strategies_on_sample_repo():
    files = load_python_files("sample_repo")
    dg = DependencyGraph()
    dg.build_from_ast(files)
    hist = extract_git_history_risk(".", list(files.keys()), max_commits=10)

    bug = BugReport(
        bug_id="BUG-AUTH-01",
        title_desc="Bearer token expiration check allows expired tokens when age equals max_age_seconds",
        stack_trace='File "sample_repo/auth_service.py", line 18, in authenticate_request',
    )

    ir_ranked = IRBaseline().compute_score(bug, files, dg, hist)
    graph_ranked = GraphOnly().compute_score(bug, files, dg, hist)
    hybrid_ranked = HybridAI().compute_score(bug, files, dg, hist)

    assert len(ir_ranked) >= 4
    assert len(graph_ranked) >= 4
    assert len(hybrid_ranked) >= 4

    top_hybrid_files = [r.file_path for r in hybrid_ranked[:2]]
    assert "token_validator.py" in top_hybrid_files or "auth_service.py" in top_hybrid_files
