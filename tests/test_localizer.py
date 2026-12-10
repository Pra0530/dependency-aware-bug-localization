"""Unit tests for Phase 3: IRBaseline, GraphOnly, and HybridAILocalizer."""

from pathlib import Path

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files
from src.ranker.hybrid_localizer import GraphOnly, HybridAI, IRBaseline
from src.ranker.ml_ranker import RF_MODEL_PATH, MLOnlyRanker, extract_code_features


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


def test_ml_ranker_features_and_hybrid_sbfl_integration():
    files = load_python_files("sample_repo")
    dg = DependencyGraph()
    dg.build_from_ast(files)
    hist = extract_git_history_risk(".", list(files.keys()), max_commits=10)

    feat = extract_code_features(
        file_path="token_validator.py",
        source=files["token_validator.py"],
        dep_graph=dg,
        sem_score=0.85,
        lex_score=0.72,
        hist_risk=0.40,
        sbfl_score=0.90,
    )
    assert len(feat) == 9
    assert feat[0] > 0  # lines of code
    assert feat[1] >= 1  # function/class count
    assert 0.0 <= feat[2] <= 1.0  # comment/docstring ratio
    assert feat[6] == 0.40  # git_risk
    assert feat[7] == 0.72  # lex_score
    assert feat[8] == 0.85  # sem_score

    assert Path(RF_MODEL_PATH).exists(), "models/rf_bug_predictor.joblib should exist"
    ml_ranker = MLOnlyRanker()
    assert ml_ranker.model is not None

    bug = BugReport(
        bug_id="BUG-AUTH-02",
        title_desc="Bearer token expiration check allows expired tokens when age equals max_age_seconds",
        stack_trace='File "sample_repo/auth_service.py", line 18, in authenticate_request',
    )
    ml_ranked = ml_ranker.compute_score(bug, files, dg, hist)
    assert len(ml_ranked) >= 4
    assert all(0.0 <= r.ml_score <= 1.0 for r in ml_ranked)

    sbfl_scores = {"token_validator.py": 0.95, "auth_service.py": 0.50}
    hybrid_with_sbfl = HybridAI().compute_score(bug, files, dg, hist, sbfl_scores=sbfl_scores)
    tv_entry = next(r for r in hybrid_with_sbfl if r.file_path == "token_validator.py")
    assert tv_entry.sbfl_score == 0.95
    assert 0.0 <= tv_entry.ml_score <= 1.0
