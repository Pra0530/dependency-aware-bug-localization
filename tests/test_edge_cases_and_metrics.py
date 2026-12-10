"""Comprehensive edge-case, negative, GNN, and metric unit tests."""

import numpy as np
import torch
from fastapi.testclient import TestClient

from src.api.app import app
from src.evaluation.metrics import average_precision, fault_coverage, reciprocal_rank, top_k_hit
from src.gnn.graph_ranker import GraphPropagationNet, JointHybridRanker
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport


def test_metrics_edge_cases():
    ranked = ["a.py", "b.py", "c.py"]
    assert top_k_hit(ranked, ["b.py"], 1) == 0.0
    assert top_k_hit(ranked, ["b.py"], 2) == 1.0
    assert reciprocal_rank(ranked, ["b.py"]) == 0.5
    assert reciprocal_rank(ranked, ["missing.py"]) == 0.0
    assert average_precision(ranked, ["a.py", "c.py"]) == (1.0 + 2.0 / 3.0) / 2.0
    assert average_precision(ranked, []) == 0.0
    assert fault_coverage(["tests/test_a.py"], ["test_a.py", "test_b.py"]) == 0.5
    assert fault_coverage([], []) == 1.0


def test_dependency_graph_handles_syntax_error_and_empty():
    dg = DependencyGraph()
    files = {
        "broken.py": "def bad(:\n  pass\n",
        "empty.py": "",
        "good.py": "def ok():\n    return 1\n",
    }
    graph = dg.build_from_ast(files)
    assert graph.number_of_nodes() == 3
    assert "good.py::ok" in dg.functions
    assert dg.get_neighbors("nonexistent.py") == []


def test_gnn_and_joint_ranker_shapes_and_weights():
    net = GraphPropagationNet(in_features=3, hidden_dim=8)
    x = torch.rand((4, 3), dtype=torch.float32)
    adj = torch.eye(4, dtype=torch.float32)
    out = net(x, adj)
    assert out.shape == (4,)
    assert torch.all((out >= 0.0) & (out <= 1.0))

    joint = JointHybridRanker()
    w = joint.fusion_weights()
    assert len(w) == 3
    assert np.isclose(sum(w), 1.0, atol=1e-4)


def test_bug_report_empty_stack_trace():
    bug = BugReport(bug_id="EMPTY-1", title_desc="Null pointer in auth", stack_trace="")
    assert bug.extract_stack_trace_files() == []
    assert "auth" in bug.tokenize()


def test_fastapi_validation_and_404():
    client = TestClient(app)
    # Invalid top_k = 0 -> 422 Unprocessable Entity
    resp_422 = client.post("/localize", json={"repo_path": "sample_repo", "title_desc": "bug", "top_k": 0})
    assert resp_422.status_code == 422

    # Non-existent repo inside workspace -> 404 Not Found
    resp_404 = client.post("/localize", json={"repo_path": "nonexistent_dir_xyz", "title_desc": "bug"})
    assert resp_404.status_code == 404
