"""Unit tests for SQLite storage layer and pytest/Ochiai test execution engine."""

from __future__ import annotations

import math
import sqlite3
import subprocess
from pathlib import Path

from src.execution import TestExecutionReport, run_pytest_and_collect
from src.storage import (
    init_db,
    list_recent_predictions,
    list_recent_test_runs,
    save_prediction,
    save_test_run,
)


def test_sqlite_init_and_prediction_persistence(tmp_path: Path) -> None:
    db_file = tmp_path / "bug_localization.db"
    initialized = init_db(db_file)
    assert initialized == db_file
    assert db_file.exists()

    with sqlite3.connect(db_file) as conn:
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
    assert {"projects", "bug_reports", "test_runs", "predictions"}.issubset(tables)

    p1 = save_prediction(
        bug_id="BUG-101",
        repo_path="sample_repo",
        top_file="token_validator.py",
        confidence=0.91,
        ranked_files=[
            {"file_path": "token_validator.py", "score": 0.91},
            {"file_path": "auth_service.py", "score": 0.62},
        ],
        title_desc="Expired token accepted when signature padding is stripped",
        stack_trace='File "sample_repo/token_validator.py", line 18, in verify',
        db_path=db_file,
    )
    p2 = save_prediction(
        bug_id="BUG-102",
        repo_path="other_repo",
        top_file="billing.py",
        confidence=0.84,
        ranked_files=[{"file_path": "billing.py", "score": 0.84}],
        title_desc="Discount calculation off by 10%",
        db_path=db_file,
    )
    assert p2 > p1

    recent = list_recent_predictions(limit=10, db_path=db_file)
    assert len(recent) == 2
    assert recent[0]["bug_id"] == "BUG-102"
    assert recent[1]["bug_id"] == "BUG-101"
    assert recent[1]["ranked_files"][0]["file_path"] == "token_validator.py"

    filtered = list_recent_predictions(limit=10, repo_path="sample_repo", db_path=db_file)
    assert len(filtered) == 1
    assert filtered[0]["bug_id"] == "BUG-101"


def test_run_pytest_and_collect_sample_repo(tmp_path: Path) -> None:
    report = run_pytest_and_collect("sample_repo")
    assert isinstance(report, TestExecutionReport)
    assert report.total == 2
    assert report.passed == 2
    assert report.failed == 0
    assert report.failing_tests == []
    assert report.error_summary == ""
    assert report.execution_time_ms > 0.0
    assert "auth_service.py" in report.ochiai_scores
    assert "billing_service.py" in report.ochiai_scores
    assert all(score == 0.0 for score in report.ochiai_scores.values())

    db_file = tmp_path / "bug_localization.db"
    run_id = save_test_run("sample_repo", report, db_path=db_file)
    assert run_id >= 1

    runs = list_recent_test_runs(limit=5, repo_path="sample_repo", db_path=db_file)
    assert len(runs) == 1
    assert runs[0]["total"] == 2
    assert runs[0]["passed"] == 2
    assert runs[0]["failed"] == 0


def test_run_pytest_and_collect_computes_ochiai_on_failures(tmp_path: Path) -> None:
    (tmp_path / "shared.py").write_text(
        "def normalize(x: int) -> int:\n    return x\n",
        encoding="utf-8",
    )
    (tmp_path / "buggy_math.py").write_text(
        "from shared import normalize\n\ndef add_one(x: int) -> int:\n    return normalize(x) + 2  # bug\n",
        encoding="utf-8",
    )
    (tmp_path / "healthy_math.py").write_text(
        "from shared import normalize\n\ndef double(x: int) -> int:\n    return normalize(x) * 2\n",
        encoding="utf-8",
    )
    tests_dir = tmp_path / "tests"
    tests_dir.mkdir()
    (tests_dir / "test_buggy.py").write_text(
        "from buggy_math import add_one\n\ndef test_add_one():\n    assert add_one(3) == 4\n",
        encoding="utf-8",
    )
    (tests_dir / "test_healthy.py").write_text(
        "from healthy_math import double\n\ndef test_double():\n    assert double(3) == 6\n",
        encoding="utf-8",
    )

    report = run_pytest_and_collect(tmp_path)
    assert report.total == 2
    assert report.passed == 1
    assert report.failed == 1
    assert len(report.failing_tests) == 1

    failure = report.failing_tests[0]
    assert "test_add_one" in failure["node_id"]
    assert "AssertionError" in failure["error_message"] or "assert 5 == 4" in failure["error_message"]
    assert "test_add_one" in report.error_summary

    # Ochiai verification:
    # buggy_math.py: failed_covering=1, passed_covering=0 -> 1 / sqrt(1*1) = 1.0
    # shared.py: failed_covering=1, passed_covering=1 -> 1 / sqrt(1*2) = 0.7071
    # healthy_math.py: failed_covering=0, passed_covering=1 -> 0.0
    assert report.ochiai_scores["buggy_math.py"] == 1.0
    assert report.ochiai_scores["shared.py"] == round(1.0 / math.sqrt(2.0), 4)
    assert report.ochiai_scores["healthy_math.py"] == 0.0


def test_run_pytest_handles_timeout(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "mod.py").write_text("x = 1\n", encoding="utf-8")

    def _raise_timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired(cmd="pytest", timeout=1)

    monkeypatch.setattr(subprocess, "run", _raise_timeout)
    report = run_pytest_and_collect(tmp_path, timeout_seconds=1)
    assert report.returncode == -1
    assert "timed out" in report.error_summary.lower()
    assert report.ochiai_scores == {"mod.py": 0.0}
