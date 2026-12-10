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
    assert body["ranked_files"]
    assert "ranked_functions" in body
    assert "recommended_tests" in body
    assert "test_reduction_rate" in body

    # Path traversal security check
    bad_resp = client.post(
        "/localize",
        json={"repo_path": "../../etc", "title_desc": "test"},
    )
    assert bad_resp.status_code == 403


def test_pr_bot_generates_comment_and_targets(tmp_path):
    from src.api.pr_bot import run_pr_bot

    res = run_pr_bot(
        repo_path="sample_repo",
        pr_title="Fix token expiration boundary in verify_token_signature",
        pr_body="Bearer token should expire when age >= max_age_seconds.",
        pr_number="42",
        out_dir=tmp_path,
    )
    assert (tmp_path / "pr_comment.md").exists()
    assert (tmp_path / "prioritized_tests.txt").exists()
    assert "Top-5 Suspect Files" in (tmp_path / "pr_comment.md").read_text(encoding="utf-8")
    assert isinstance(res["recommended_tests"], list)


def test_dashboard_export(tmp_path):
    dash = Dashboard()
    out = dash.export_report(tmp_path / "report.json")
    assert out.exists()
