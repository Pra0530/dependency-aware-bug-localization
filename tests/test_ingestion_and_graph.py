"""Unit tests for Phase 2: BugReport, RepoLoader, Git history risk, and DependencyGraph."""

from pathlib import Path

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import (
    BugReport,
    extract_git_history_risk,
    load_python_files,
    load_source_files,
)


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


def test_load_java_files_and_dependency_graph():
    files = load_source_files("sample_java_repo")
    assert "Calculator.java" in files
    assert "TaxService.java" in files
    assert "TaxServiceTest.java" in files

    dg = DependencyGraph()
    graph = dg.build_from_ast(files)
    assert graph.number_of_nodes() == 3
    assert graph.has_edge("TaxService.java", "Calculator.java")
    assert graph.has_edge("TaxServiceTest.java", "TaxService.java")
    assert "Calculator.java" in dg.get_neighbors("TaxService.java", direction="out")

    # Java Class.method function-level granularity checks
    assert "Calculator.java::Calculator.multiply" in dg.functions
    assert "TaxService.java::TaxService.computeTax" in dg.functions
    assert "TaxServiceTest.java::TaxServiceTest.testComputeTax" in dg.functions
    assert dg.function_graph.has_edge(
        "TaxService.java::TaxService.computeTax",
        "Calculator.java::Calculator.multiply",
    )
    assert dg.function_graph.has_edge(
        "TaxServiceTest.java::TaxServiceTest.testComputeTax",
        "TaxService.java::TaxService.computeTax",
    )

    # Java import_declaration resolution check
    java_import_files = {
        "com/example/Helper.java": "package com.example;\npublic class Helper { public int ping() { return 1; } }\n",
        "com/example/Runner.java": "package com.example;\nimport com.example.Helper;\npublic class Runner { public int run(Helper h) { return h.ping(); } }\n",
    }
    dg_imp = DependencyGraph()
    imp_graph = dg_imp.build_from_ast(java_import_files)
    assert imp_graph.has_edge("com/example/Runner.java", "com/example/Helper.java")
    assert "import" in imp_graph["com/example/Runner.java"]["com/example/Helper.java"]["types"]
