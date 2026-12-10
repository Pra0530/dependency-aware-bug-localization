"""Download and clean the SWE-bench Lite dataset for bug localization & test recommendation."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

DATA_DIR = Path("data")
PARQUET_URL = "https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite/resolve/main/data/test-00000-of-00001.parquet"
PATCH_FILE_RE = re.compile(r"^[+-]{3} [ab]/(.+?)(?:\s|$)")


def extract_files_from_patch(patch: str) -> list[str]:
    """Extract unique modified file paths from a unified diff patch."""
    if not patch:
        return []
    files: set[str] = set()
    for line in patch.splitlines():
        match = PATCH_FILE_RE.match(line)
        if match:
            path = match.group(1).strip()
            if path != "/dev/null" and path.endswith(".py"):
                files.add(path)
    return sorted(files)


def clean_text(text: str) -> str:
    """Normalize whitespace and strip noisy markdown artifacts from bug reports."""
    if not text:
        return ""
    text = re.sub(r"\r\n?", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def parse_test_list(raw: Any) -> list[str]:
    """Parse FAIL_TO_PASS / PASS_TO_PASS fields which may be JSON strings, lists, or arrays."""
    if raw is None:
        return []
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, list):
        return [str(x) for x in raw]
    if isinstance(raw, str):
        if not raw.strip():
            return []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return [str(x) for x in parsed]
        except json.JSONDecodeError:
            return [raw]
    return []


def download_and_clean(output_dir: Path = DATA_DIR) -> dict[str, Any]:
    """Load SWE-bench/SWE-bench_Lite parquet, clean records, and save to data/."""
    output_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = output_dir / "swebench_lite.parquet"
    if not parquet_path.exists():
        import urllib.request
        urllib.request.urlretrieve(PARQUET_URL, parquet_path)

    df = pd.read_parquet(parquet_path)
    ds = df.to_dict(orient="records")

    cleaned: list[dict[str, Any]] = []
    repo_counts: Counter[str] = Counter()

    for row in ds:
        gt_files = extract_files_from_patch(row.get("patch", ""))
        test_files = extract_files_from_patch(row.get("test_patch", ""))
        problem = clean_text(row.get("problem_statement", ""))
        if not gt_files or not problem:
            continue

        record = {
            "instance_id": row["instance_id"],
            "repo": row["repo"],
            "base_commit": row["base_commit"],
            "problem_statement": problem,
            "hints_text": clean_text(row.get("hints_text", "")),
            "ground_truth_files": gt_files,
            "ground_truth_test_files": test_files,
            "fail_to_pass": parse_test_list(row.get("FAIL_TO_PASS")),
            "pass_to_pass": parse_test_list(row.get("PASS_TO_PASS")),
            "patch": row.get("patch", ""),
        }
        cleaned.append(record)
        repo_counts[row["repo"]] += 1

    clean_path = output_dir / "swebench_lite_clean.json"
    clean_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")

    summary = {
        "dataset": "SWE-bench/SWE-bench_Lite",
        "total_raw": len(ds),
        "total_clean_python": len(cleaned),
        "repos": dict(repo_counts.most_common()),
    }
    summary_path = output_dir / "dataset_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    stats = download_and_clean()
    print(json.dumps(stats, indent=2))
