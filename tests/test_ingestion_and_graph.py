"""Unit tests for Phase 2: BugReport, RepoLoader, Git history risk, and DependencyGraph."""

from pathlib import Path

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files


def test_bug_report_tokenize_and_stack_trace():
    report = BugReport(
        bug_id="BUG-1",
        title_desc="Token expiration check fails in verifyTokenSignature",
        stack_trace='File "sample_repo/token_validator.py", line 24, in verify_token_signature',
    )
    tokens = report.tokenize()
    assert "token" in tokens
    assert "signature" in tokens
    assert report.extract_stack_trace_files() == ["sample_repo/token_validator.py"]


def test_load_python_files_and_dependency_graph():
    repo_root = Path("sample_repo")
    files = load_python_files(repo_root)
    assert "auth_service.py" in files
    assert "token_validator.py" in files

    dg = DependencyGraph()
    graph = dg.build_from_ast(files)
    assert graph.number_of_nodes() >= 6
    assert graph.has_edge("auth_service.py", "token_validator.py")
    assert graph.has_edge("billing_service.py", "auth_service.py")
    assert "token_validator.py" in dg.get_neighbors("auth_service.py", direction="out")

    # Function-level granularity checks
    assert "token_validator.py::verify_token_signature" in dg.functions
    assert "auth_service.py::AuthService.authenticate_request" in dg.functions
    assert dg.function_graph.has_edge(
        "auth_service.py::AuthService.authenticate_request",
        "token_validator.py::verify_token_signature",
    )


def test_git_history_risk_on_repo():
    files = load_python_files("sample_repo")
    risk = extract_git_history_risk(".", list(files.keys()), max_commits=20)
    assert set(risk.keys()) == set(files.keys())
