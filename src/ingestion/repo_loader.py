"""Repository, BugReport, and GitPython historical risk ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import git


STACK_TRACE_FILE_RE = re.compile(r'File\s+"([^"]+\.py)"')
IDENTIFIER_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]{1,}")


@dataclass
class BugReport:
    """Represents a bug report with optional stack trace and embedding cache."""

    bug_id: str
    title_desc: str
    stack_trace: str = ""
    _embedding: Any = field(default=None, repr=False, compare=False)

    def full_text(self) -> str:
        """Combine title/description and stack trace for semantic encoding."""
        if self.stack_trace:
            return f"{self.title_desc}\n\n{self.stack_trace}".strip()
        return self.title_desc.strip()

    def tokenize(self) -> list[str]:
        """Tokenize bug report text into normalized code/word identifiers."""
        raw_tokens = IDENTIFIER_RE.findall(self.full_text())
        tokens: list[str] = []
        for tok in raw_tokens:
            # Split camelCase and snake_case so identifiers match natural language
            parts = re.sub(r"([a-z0-9])([A-Z])", r"\1 \2", tok).replace("_", " ").split()
            tokens.append(tok.lower())
            if len(parts) > 1:
                tokens.extend(p.lower() for p in parts if len(p) > 1)
        return tokens

    def extract_stack_trace_files(self) -> list[str]:
        """Extract Python file paths mentioned in any embedded stack trace."""
        return list(dict.fromkeys(STACK_TRACE_FILE_RE.findall(self.full_text())))

    def get_embedding(self, encoder: Any = None) -> Any:
        """Return cached embedding or compute one with the provided encoder."""
        if self._embedding is None and encoder is not None:
            self._embedding = encoder.encode_text(self.full_text())
        return self._embedding


def load_source_files(
    repo_path: str | Path,
    extensions: tuple[str, ...] = (".py", ".java"),
    max_files: int = 2000,
) -> dict[str, str]:
    """Load source files matching ``extensions`` in a repository keyed by POSIX relative path."""
    root = Path(repo_path).resolve()
    files: dict[str, str] = {}
    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        "build",
        "dist",
        "target",
        "out",
        ".gradle",
    }

    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix not in extensions:
            continue
        if any(part in skip_dirs for part in path.relative_to(root).parts):
            continue
        rel = path.relative_to(root).as_posix()
        try:
            files[rel] = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(files) >= max_files:
            break
    return files


def load_source_files(
    repo_path: str | Path,
    extensions: tuple[str, ...] = (".py", ".java", ".js", ".jsx", ".ts", ".tsx", ".html", ".css"),
    max_files: int = 2000,
) -> dict[str, str]:
    """Load source files matching any of the given extensions keyed by POSIX relative path."""
    root = Path(repo_path).resolve()
    files: dict[str, str] = {}
    skip_dirs = {
        ".git",
        ".venv",
        "venv",
        "__pycache__",
        ".pytest_cache",
        "node_modules",
        "build",
        "dist",
        ".next",
    }
    norm_exts = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}

    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        rel_parts = path.relative_to(root).parts
        if any(part in skip_dirs for part in rel_parts):
            continue
        if path.suffix.lower() not in norm_exts:
            continue
        rel = path.relative_to(root).as_posix()
        try:
            files[rel] = path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        if len(files) >= max_files:
            break
    return files


def load_python_files(repo_path: str | Path, max_files: int = 2000) -> dict[str, str]:
    """Load all .py files in a repository keyed by POSIX relative path."""
    return load_source_files(repo_path, extensions=(".py",), max_files=max_files)


def extract_git_history_risk(
    repo_path: str | Path,
    file_paths: list[str],
    max_commits: int = 300,
) -> dict[str, float]:
    """Compute normalized historical bug-fix / churn risk per file using GitPython."""
    risk: dict[str, float] = {fp: 0.0 for fp in file_paths}
    root = Path(repo_path).resolve()
    if not (root / ".git").exists():
        return risk

    bug_keywords = ("fix", "bug", "error", "crash", "issue", "patch", "resolve", "regress")
    try:
        repo = git.Repo(root)
        for commit in repo.iter_commits(max_count=max_commits):
            msg = (commit.message or "").lower()
            weight = 2.0 if any(k in msg for k in bug_keywords) else 0.5
            try:
                changed = list(commit.stats.files.keys())
            except Exception:
                continue
            for fp in changed:
                if fp in risk:
                    risk[fp] += weight
    except Exception:
        return risk

    max_val = max(risk.values(), default=0.0)
    if max_val > 0:
        risk = {fp: round(val / max_val, 6) for fp, val in risk.items()}
    return risk
