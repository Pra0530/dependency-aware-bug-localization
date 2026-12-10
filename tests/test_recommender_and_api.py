"""Unit and API tests for Phase 4: TestRecommender, FastAPI endpoints, and Dashboard."""

from fastapi.testclient import TestClient

from src.api.app import app
from src.dashboard.app import Dashboard
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, load_python_files
from src.ranker.hybrid_localizer import HybridAI
from src.test_recommender.recommender import TestRecommender


def test_test_recommender_traces_impacted_tests():
    files = load_python_files("sample_repo")
    dg = DependencyGraph()
    dg.build_from_ast(files)

    bug = BugReport(
        bug_id="BUG-TEST-1",
        title_desc="verify_token_signature fails on boundary expiration",
    )
    ranked = HybridAI().compute_score(bug, files, dg)
    recommender = TestRecommender()
    recommender.discover_tests(files)
    tests, reduction = recommender.prioritize_tests(ranked, dg, top_k_files=2)

    assert len(recommender.test_suite) == 2
    assert len(tests) >= 1
    assert 0.0 <= reduction <= 1.0


def test_fastapi_endpoints():
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok"}

    resp = client.post(
        "/recommend",
        json={
            "repo_path": "sample_repo",
            "bug_id": "API-1",
            "title_desc": "Token expiration bug in token_validator",
            "strategy": "hybrid",
            "top_k": 5,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["ranked_files"]) >= 1
    assert "recommended_tests" in body
    assert "test_reduction_rate" in body


def test_dashboard_export(tmp_path):
    dash = Dashboard()
    out = dash.export_report(tmp_path / "report.json")
    assert out.exists()
