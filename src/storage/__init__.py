"""SQLite persistence layer for bug localization predictions and test runs."""

from src.storage.db import (
    DEFAULT_DB_PATH,
    get_connection,
    init_db,
    list_recent_predictions,
    list_recent_test_runs,
    save_bug_report,
    save_prediction,
    save_project,
    save_test_run,
)

__all__ = [
    "DEFAULT_DB_PATH",
    "get_connection",
    "init_db",
    "list_recent_predictions",
    "list_recent_test_runs",
    "save_bug_report",
    "save_prediction",
    "save_project",
    "save_test_run",
]
