"""Test Execution Engine & SBFL Ochiai Bug Detection Engine."""

from __future__ import annotations

import math
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import networkx as nx

from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import load_python_files

TEST_RESULT_RE = re.compile(
    r"^(?P<node_id>\S+?::\S+)\s+(?P<status>PASSED|FAILED|ERROR)(?:\s+\[\s*\d+%\])?\s*$"
)
SHORT_SUMMARY_FAIL_RE = re.compile(r"^(?:FAILED|ERROR)\s+(?P<node_id>\S+?::\S+)(?:\s+-\s+(?P<msg>.*))?$")
FAILURE_HEADER_RE = re.compile(r"^_{3,}\s+(?P<title>.+?)\s+_{3,}$")
SECTION_HEADER_RE = re.compile(r"^={3,}\s+(?P<title>.+?)\s+={3,}$")
SHORT_TB_FILE_RE = re.compile(r'([^\s":]+\.py):\d+')
STD_TB_FILE_RE = re.compile(r'File\s+"([^"]+\.py)"')


@dataclass
class FailingTestDetail:
    """Structured details for a single failing or errored pytest case."""

    node_id: str
    error_message: str
    traceback: str
    traceback_files: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class TestExecutionReport:
    """Structured report from running pytest and computing SBFL Ochiai scores."""

    __test__ = False

    total: int
    passed: int
    failed: int
    failing_tests: list[dict[str, Any]]
    error_summary: str
    ochiai_scores: dict[str, float]
    execution_time_ms: float
    passed_tests: list[str] = field(default_factory=list)
    returncode: int = 0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _normalize_repo_file(
    raw_path: str,
    repo_root: Path,
    known_files: set[str],
) -> str | None:
    """Normalize a raw file path from pytest output to a relative repo POSIX path."""
    cleaned = raw_path.strip().replace("\\", "/")
    if cleaned in known_files:
        return cleaned

    prefix = f"{repo_root.name}/"
    if cleaned.startswith(prefix):
        stripped = cleaned[len(prefix) :]
        if stripped in known_files:
            return stripped

    candidate = Path(raw_path)
    if candidate.is_absolute():
        try:
            rel = candidate.resolve().relative_to(repo_root).as_posix()
            if rel in known_files:
                return rel
        except ValueError:
            pass

    for fp in known_files:
        if cleaned.endswith(f"/{fp}") or cleaned == fp:
            return fp
    return None


def _extract_traceback_files(
    tb_text: str,
    repo_root: Path,
    known_files: set[str],
) -> list[str]:
    """Extract ordered unique repository-relative Python file paths from a traceback."""
    raw_matches: list[str] = []
    raw_matches.extend(SHORT_TB_FILE_RE.findall(tb_text))
    raw_matches.extend(STD_TB_FILE_RE.findall(tb_text))

    seen: set[str] = set()
    normalized: list[str] = []
    for raw in raw_matches:
        norm = _normalize_repo_file(raw, repo_root, known_files)
        if norm and norm not in seen:
            seen.add(norm)
            normalized.append(norm)
    return normalized


def _parse_failure_blocks(output: str) -> dict[str, str]:
    """Extract per-test traceback blocks from pytest's FAILURES/ERRORS sections."""
    blocks: dict[str, str] = {}
    in_failure_section = False
    current_title: str | None = None
    current_lines: list[str] = []

    for line in output.splitlines():
        sec_match = SECTION_HEADER_RE.match(line.strip())
        if sec_match:
            title_upper = sec_match.group("title").upper()
            if current_title is not None:
                blocks[current_title] = "\n".join(current_lines).strip()
                current_title = None
                current_lines = []
            in_failure_section = "FAILURES" in title_upper or "ERRORS" in title_upper
            continue

        if not in_failure_section:
            continue

        hdr_match = FAILURE_HEADER_RE.match(line.strip())
        if hdr_match:
            if current_title is not None:
                blocks[current_title] = "\n".join(current_lines).strip()
            current_title = hdr_match.group("title").strip()
            current_lines = []
        elif current_title is not None:
            current_lines.append(line)

    if current_title is not None:
        blocks[current_title] = "\n".join(current_lines).strip()

    return blocks


def _match_failure_block(node_id: str, blocks: dict[str, str]) -> str:
    """Match a pytest node_id to its extracted failure traceback block."""
    test_name = node_id.split("::")[-1]
    if test_name in blocks:
        return blocks[test_name]
    dotted = ".".join(node_id.split("::")[1:])
    if dotted in blocks:
        return blocks[dotted]
    for title, body in blocks.items():
        if test_name in title or title in node_id:
            return body
    return ""


def _extract_error_message(tb_text: str, fallback: str = "") -> str:
    """Extract concise exception/assertion message lines from a pytest traceback."""
    e_lines = [line[1:].strip() for line in tb_text.splitlines() if line.startswith("E   ") or line.startswith("E\t")]
    if e_lines:
        return " | ".join(e_lines)
    non_empty = [line.strip() for line in tb_text.splitlines() if line.strip()]
    if non_empty:
        return non_empty[-1]
    return fallback


def compute_ochiai_scores(
    dep_graph: DependencyGraph,
    passed_tests: list[str],
    failing_tests: list[dict[str, Any]],
    repo_root: Path,
    known_files: set[str],
) -> dict[str, float]:
    """Compute SBFL Ochiai suspiciousness per source file using DependencyGraph + tracebacks.

    Formula:
        suspiciousness = failed_covering / sqrt(total_failed * (failed_covering + passed_covering))
    """
    source_files = sorted(fp for fp in known_files if "test" not in fp.lower())
    source_set = set(source_files)
    total_failed = len(failing_tests)

    if not source_files:
        return {}
    if total_failed == 0:
        return {fp: 0.0 for fp in source_files}

    def _covered_for_test(node_id: str, extra_tb_files: list[str] | None = None) -> set[str]:
        covered: set[str] = set()
        raw_test_file = node_id.split("::")[0]
        test_file = _normalize_repo_file(raw_test_file, repo_root, known_files)
        if test_file and test_file in dep_graph.graph:
            descendants = nx.descendants(dep_graph.graph, test_file)
            covered.update(fp for fp in descendants if fp in source_set)
        if extra_tb_files:
            covered.update(fp for fp in extra_tb_files if fp in source_set)
        return covered

    passed_coverages = [_covered_for_test(nid) for nid in passed_tests]
    failed_coverages = [
        _covered_for_test(item["node_id"], item.get("traceback_files", []))
        for item in failing_tests
    ]

    scores: dict[str, float] = {}
    for fp in source_files:
        failed_covering = sum(1 for cov in failed_coverages if fp in cov)
        passed_covering = sum(1 for cov in passed_coverages if fp in cov)
        if failed_covering == 0:
            scores[fp] = 0.0
            continue
        denom = math.sqrt(total_failed * (failed_covering + passed_covering))
        scores[fp] = round(failed_covering / denom, 4) if denom > 0 else 0.0

    return dict(sorted(scores.items(), key=lambda kv: (-kv[1], kv[0])))


def run_pytest_and_collect(
    repo_path: str | Path,
    *,
    timeout_seconds: int = 60,
) -> TestExecutionReport:
    """Execute pytest on repo_path in a subprocess and compute SBFL Ochiai scores."""
    repo_root = Path(repo_path).resolve()
    if not repo_root.exists():
        raise FileNotFoundError(f"Repository path does not exist: {repo_path}")

    files = load_python_files(repo_root)
    known_files = set(files.keys())
    dep_graph = DependencyGraph()
    dep_graph.build_from_ast(files)

    env = os.environ.copy()
    existing_pp = env.get("PYTHONPATH", "")
    pp_parts = [str(repo_root), str(repo_root.parent)]
    if existing_pp:
        pp_parts.append(existing_pp)
    env["PYTHONPATH"] = os.pathsep.join(pp_parts)

    cmd = [sys.executable, "-m", "pytest", str(repo_root), "-v", "--tb=short"]
    start = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(repo_root),
            env=env,
            capture_output=True,
            text=True,
            timeout=timeout_seconds,
        )
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        combined_output = f"{proc.stdout}\n{proc.stderr}".strip()
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        elapsed_ms = round((time.perf_counter() - start) * 1000.0, 2)
        return TestExecutionReport(
            total=0,
            passed=0,
            failed=0,
            failing_tests=[],
            error_summary=f"Pytest execution timed out after {timeout_seconds}s: {exc}",
            ochiai_scores={fp: 0.0 for fp in sorted(known_files) if "test" not in fp.lower()},
            execution_time_ms=elapsed_ms,
            passed_tests=[],
            returncode=-1,
        )

    passed_tests: list[str] = []
    failed_node_ids: list[str] = []
    summary_msgs: dict[str, str] = {}

    for line in combined_output.splitlines():
        stripped = line.strip()
        res_match = TEST_RESULT_RE.match(stripped)
        if res_match:
            nid = res_match.group("node_id")
            status = res_match.group("status")
            if status == "PASSED":
                if nid not in passed_tests:
                    passed_tests.append(nid)
            else:
                if nid not in failed_node_ids:
                    failed_node_ids.append(nid)
            continue

        sum_match = SHORT_SUMMARY_FAIL_RE.match(stripped)
        if sum_match:
            nid = sum_match.group("node_id")
            if nid not in failed_node_ids:
                failed_node_ids.append(nid)
            if sum_match.group("msg"):
                summary_msgs[nid] = sum_match.group("msg").strip()

    failure_blocks = _parse_failure_blocks(combined_output)
    failing_details: list[dict[str, Any]] = []
    for nid in failed_node_ids:
        tb_text = _match_failure_block(nid, failure_blocks)
        err_msg = _extract_error_message(tb_text, fallback=summary_msgs.get(nid, "Test failed"))
        tb_files = _extract_traceback_files(tb_text, repo_root, known_files)
        detail = FailingTestDetail(
            node_id=nid,
            error_message=err_msg,
            traceback=tb_text,
            traceback_files=tb_files,
        )
        failing_details.append(detail.to_dict())

    ochiai_scores = compute_ochiai_scores(
        dep_graph=dep_graph,
        passed_tests=passed_tests,
        failing_tests=failing_details,
        repo_root=repo_root,
        known_files=known_files,
    )

    if failing_details:
        error_summary = "; ".join(
            f"{item['node_id']}: {item['error_message']}" for item in failing_details
        )
    elif returncode not in (0, 5):
        error_summary = combined_output[-500:] if combined_output else f"Pytest exited with code {returncode}"
    else:
        error_summary = ""

    total = len(passed_tests) + len(failing_details)
    return TestExecutionReport(
        total=total,
        passed=len(passed_tests),
        failed=len(failing_details),
        failing_tests=failing_details,
        error_summary=error_summary,
        ochiai_scores=ochiai_scores,
        execution_time_ms=elapsed_ms,
        passed_tests=passed_tests,
        returncode=returncode,
    )
