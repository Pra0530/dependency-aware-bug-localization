"""SQLite database schema and helper functions for bug localization."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DEFAULT_DB_PATH = Path("data/bug_localization.db")


def _utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def get_connection(db_path: str | Path = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with Row factory and foreign keys enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


def init_db(db_path: str | Path = DEFAULT_DB_PATH) -> Path:
    """Initialize the SQLite database and create required tables if missing."""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS projects (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                repo_path TEXT NOT NULL UNIQUE,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS bug_reports (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
                bug_id TEXT NOT NULL,
                title_desc TEXT NOT NULL,
                stack_trace TEXT NOT NULL DEFAULT '',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS test_runs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
                repo_path TEXT NOT NULL,
                total INTEGER NOT NULL,
                passed INTEGER NOT NULL,
                failed INTEGER NOT NULL,
                failing_tests_json TEXT NOT NULL,
                error_summary TEXT NOT NULL DEFAULT '',
                ochiai_scores_json TEXT NOT NULL,
                execution_time_ms REAL NOT NULL,
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                project_id INTEGER REFERENCES projects(id) ON DELETE CASCADE,
                bug_report_id INTEGER REFERENCES bug_reports(id) ON DELETE SET NULL,
                bug_id TEXT NOT NULL,
                repo_path TEXT NOT NULL,
                top_file TEXT NOT NULL,
                confidence REAL NOT NULL,
                ranked_files_json TEXT NOT NULL,
                created_at TEXT NOT NULL
            );
            """
        )
    return path


def _upsert_project(
    conn: sqlite3.Connection,
    repo_path: str,
    project_name: str | None = None,
) -> int:
    """Insert or fetch a project row by repo_path and return its ID."""
    norm_path = str(repo_path)
    row = conn.execute(
        "SELECT id FROM projects WHERE repo_path = ?",
        (norm_path,),
    ).fetchone()
    if row is not None:
        return int(row["id"])

    name = project_name or Path(norm_path).name or norm_path
    cur = conn.execute(
        "INSERT INTO projects (name, repo_path, created_at) VALUES (?, ?, ?)",
        (name, norm_path, _utc_now_iso()),
    )
    assert cur.lastrowid is not None
    return int(cur.lastrowid)


def save_project(
    repo_path: str | Path,
    name: str | None = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Save or fetch a project record and return its primary key ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        return _upsert_project(conn, str(repo_path), project_name=name)


def save_bug_report(
    bug_id: str,
    title_desc: str,
    *,
    stack_trace: str = "",
    repo_path: str | Path | None = None,
    project_name: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a bug report and return its primary key ID."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        project_id: int | None = None
        if repo_path is not None:
            project_id = _upsert_project(conn, str(repo_path), project_name=project_name)
        cur = conn.execute(
            """
            INSERT INTO bug_reports (project_id, bug_id, title_desc, stack_trace, created_at)
            VALUES (?, ?, ?, ?, ?)
            """,
            (project_id, bug_id, title_desc, stack_trace, _utc_now_iso()),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def save_test_run(
    repo_path: str | Path,
    report: Any,
    *,
    project_name: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a TestExecutionReport (or dict) into the test_runs table."""
    init_db(db_path)
    data = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    repo_str = str(repo_path)

    with get_connection(db_path) as conn:
        project_id = _upsert_project(conn, repo_str, project_name=project_name)
        cur = conn.execute(
            """
            INSERT INTO test_runs (
                project_id, repo_path, total, passed, failed,
                failing_tests_json, error_summary, ochiai_scores_json,
                execution_time_ms, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                repo_str,
                int(data.get("total", 0)),
                int(data.get("passed", 0)),
                int(data.get("failed", 0)),
                json.dumps(data.get("failing_tests", [])),
                str(data.get("error_summary", "")),
                json.dumps(data.get("ochiai_scores", {})),
                float(data.get("execution_time_ms", 0.0)),
                _utc_now_iso(),
            ),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def save_prediction(
    bug_id: str,
    repo_path: str | Path,
    top_file: str,
    confidence: float,
    ranked_files: list[dict[str, Any]],
    *,
    title_desc: str = "",
    stack_trace: str = "",
    project_name: str | None = None,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> int:
    """Persist a localization prediction (and linked project/bug_report) and return its ID."""
    init_db(db_path)
    repo_str = str(repo_path)

    with get_connection(db_path) as conn:
        project_id = _upsert_project(conn, repo_str, project_name=project_name)
        bug_report_id: int | None = None
        if title_desc or stack_trace:
            bug_cur = conn.execute(
                """
                INSERT INTO bug_reports (project_id, bug_id, title_desc, stack_trace, created_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (project_id, bug_id, title_desc, stack_trace, _utc_now_iso()),
            )
            bug_report_id = int(bug_cur.lastrowid) if bug_cur.lastrowid is not None else None

        cur = conn.execute(
            """
            INSERT INTO predictions (
                project_id, bug_report_id, bug_id, repo_path,
                top_file, confidence, ranked_files_json, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                project_id,
                bug_report_id,
                bug_id,
                repo_str,
                top_file,
                float(confidence),
                json.dumps(ranked_files),
                _utc_now_iso(),
            ),
        )
        assert cur.lastrowid is not None
        return int(cur.lastrowid)


def list_recent_predictions(
    limit: int = 20,
    repo_path: str | Path | None = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return recent localization predictions ordered from newest to oldest."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if repo_path is not None:
            rows = conn.execute(
                """
                SELECT id, project_id, bug_report_id, bug_id, repo_path,
                       top_file, confidence, ranked_files_json, created_at
                FROM predictions
                WHERE repo_path = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(repo_path), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, project_id, bug_report_id, bug_id, repo_path,
                       top_file, confidence, ranked_files_json, created_at
                FROM predictions
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "id": row["id"],
                "project_id": row["project_id"],
                "bug_report_id": row["bug_report_id"],
                "bug_id": row["bug_id"],
                "repo_path": row["repo_path"],
                "top_file": row["top_file"],
                "confidence": row["confidence"],
                "ranked_files": json.loads(row["ranked_files_json"]),
                "created_at": row["created_at"],
            }
        )
    return results


def list_recent_test_runs(
    limit: int = 20,
    repo_path: str | Path | None = None,
    *,
    db_path: str | Path = DEFAULT_DB_PATH,
) -> list[dict[str, Any]]:
    """Return recent test runs ordered from newest to oldest."""
    init_db(db_path)
    with get_connection(db_path) as conn:
        if repo_path is not None:
            rows = conn.execute(
                """
                SELECT id, project_id, repo_path, total, passed, failed,
                       failing_tests_json, error_summary, ochiai_scores_json,
                       execution_time_ms, created_at
                FROM test_runs
                WHERE repo_path = ?
                ORDER BY id DESC
                LIMIT ?
                """,
                (str(repo_path), int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT id, project_id, repo_path, total, passed, failed,
                       failing_tests_json, error_summary, ochiai_scores_json,
                       execution_time_ms, created_at
                FROM test_runs
                ORDER BY id DESC
                LIMIT ?
                """,
                (int(limit),),
            ).fetchall()

    results: list[dict[str, Any]] = []
    for row in rows:
        results.append(
            {
                "id": row["id"],
                "project_id": row["project_id"],
                "repo_path": row["repo_path"],
                "total": row["total"],
                "passed": row["passed"],
                "failed": row["failed"],
                "failing_tests": json.loads(row["failing_tests_json"]),
                "error_summary": row["error_summary"],
                "ochiai_scores": json.loads(row["ochiai_scores_json"]),
                "execution_time_ms": row["execution_time_ms"],
                "created_at": row["created_at"],
            }
        )
    return results
