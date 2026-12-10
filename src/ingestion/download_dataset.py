"""Download and clean SWE-bench and multi-language bug localization datasets."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd

DATA_DIR = Path("data")
PARQUET_URL = "https://huggingface.co/datasets/SWE-bench/SWE-bench_Lite/resolve/main/data/test-00000-of-00001.parquet"
PATCH_FILE_RE = re.compile(r"^[+-]{3} [ab]/(.+?)(?:\s|$)")
SUPPORTED_EXTENSIONS: tuple[str, ...] = (".py", ".js", ".jsx", ".ts", ".tsx", ".html", ".css")

DATASET_ALIASES: dict[str, str] = {
    "swebench_lite": "SWE-bench/SWE-bench_Lite",
    "swebench_verified": "SWE-bench/SWE-bench_Verified",
    "swebench_extra": "nebius/SWE-bench-extra",
    "loc_bench": "czlll/Loc-Bench_V1",
    "swebench_multimodal": "SWE-bench/SWE-bench_Multimodal",
    "swe_polybench": "AmazonScience/SWE-PolyBench",
}


def extract_files_from_patch(
    patch: str,
    extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS,
) -> list[str]:
    """Extract unique modified file paths from a unified diff patch."""
    if not patch:
        return []
    norm_exts = tuple(ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions)
    files: set[str] = set()
    for line in patch.splitlines():
        match = PATCH_FILE_RE.match(line)
        if match:
            path = match.group(1).strip()
            if path != "/dev/null" and (not norm_exts or path.lower().endswith(norm_exts)):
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
        gt_files = extract_files_from_patch(row.get("patch", ""), extensions=(".py",))
        test_files = extract_files_from_patch(row.get("test_patch", ""), extensions=(".py",))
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


def _load_hf_rows(
    hf_name: str,
    split: str = "test",
    max_rows: int | None = None,
) -> list[dict[str, Any]]:
    """Load rows from a Hugging Face dataset with optional row cap."""
    from datasets import load_dataset  # lazy import to keep module lightweight

    candidate_splits = [split] + [s for s in ("test", "dev", "train") if s != split]
    ds = None
    last_err: Exception | None = None
    for sp in candidate_splits:
        try:
            ds = load_dataset(hf_name, split=sp)
            break
        except Exception as exc:
            last_err = exc
    if ds is None:
        raise RuntimeError(f"Failed to load dataset {hf_name}: {last_err}") from last_err

    if max_rows is not None and max_rows > 0:
        ds = ds.select(range(min(max_rows, len(ds))))
    return [dict(row) for row in ds]


def _parse_json_or_list(raw: Any) -> list[Any]:
    """Parse list-like or JSON-encoded metadata fields while preserving dicts/strings."""
    if raw is None:
        return []
    if hasattr(raw, "tolist"):
        raw = raw.tolist()
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str):
        if not raw.strip():
            return []
        try:
            parsed = json.loads(raw)
            if isinstance(parsed, list):
                return parsed
        except json.JSONDecodeError:
            return [raw]
    return []


def _clean_rows(
    rows: list[dict[str, Any]],
    dataset_label: str,
    slug: str,
    output_dir: Path,
    extensions: tuple[str, ...] = SUPPORTED_EXTENSIONS,
    preserve_function_fields: bool = False,
) -> dict[str, Any]:
    """Normalize raw dataset rows into a standard cleaned JSON artifact."""
    output_dir.mkdir(parents=True, exist_ok=True)
    cleaned: list[dict[str, Any]] = []
    repo_counts: Counter[str] = Counter()

    for row in rows:
        patch = row.get("patch", "") or ""
        gt_files = extract_files_from_patch(patch, extensions=extensions)
        if not gt_files and row.get("modified_files"):
            gt_files = [str(f) for f in _parse_json_or_list(row.get("modified_files"))]
        test_files = extract_files_from_patch(row.get("test_patch", "") or "", extensions=extensions)
        problem = clean_text(row.get("problem_statement", "") or row.get("issue_description", "") or "")
        if not gt_files or not problem:
            continue

        repo = str(row.get("repo", "unknown"))
        record: dict[str, Any] = {
            "instance_id": row.get("instance_id", ""),
            "repo": repo,
            "base_commit": row.get("base_commit", ""),
            "problem_statement": problem,
            "hints_text": clean_text(row.get("hints_text", "") or ""),
            "ground_truth_files": gt_files,
            "ground_truth_test_files": test_files,
            "fail_to_pass": parse_test_list(row.get("FAIL_TO_PASS")),
            "pass_to_pass": parse_test_list(row.get("PASS_TO_PASS")),
            "patch": patch,
        }
        if preserve_function_fields:
            record["edit_functions"] = _parse_json_or_list(row.get("edit_functions"))
            record["added_functions"] = _parse_json_or_list(row.get("added_functions"))
        if "language" in row and row["language"] is not None:
            record["language"] = row["language"]

        cleaned.append(record)
        repo_counts[repo] += 1

    clean_path = output_dir / f"{slug}_clean.json"
    clean_path.write_text(json.dumps(cleaned, indent=2), encoding="utf-8")

    summary = {
        "dataset": dataset_label,
        "total_raw": len(rows),
        "total_clean": len(cleaned),
        "output_file": str(clean_path),
        "repos": dict(repo_counts.most_common()),
    }
    summary_path = output_dir / f"{slug}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_swebench_verified(
    output_dir: Path = DATA_DIR,
    split: str = "test",
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Download and clean SWE-bench/SWE-bench_Verified."""
    rows = _load_hf_rows(DATASET_ALIASES["swebench_verified"], split=split, max_rows=max_rows)
    return _clean_rows(
        rows,
        dataset_label=DATASET_ALIASES["swebench_verified"],
        slug="swebench_verified",
        output_dir=output_dir,
        extensions=(".py",),
    )


def load_swebench_extra(
    output_dir: Path = DATA_DIR,
    split: str = "train",
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Download and clean nebius/SWE-bench-extra with an optional max_rows limit."""
    rows = _load_hf_rows(DATASET_ALIASES["swebench_extra"], split=split, max_rows=max_rows)
    return _clean_rows(
        rows,
        dataset_label=DATASET_ALIASES["swebench_extra"],
        slug="swebench_extra",
        output_dir=output_dir,
        extensions=(".py",),
    )


def load_loc_bench(
    output_dir: Path = DATA_DIR,
    split: str = "test",
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Download and clean czlll/Loc-Bench_V1, preserving edit_functions and added_functions."""
    rows = _load_hf_rows(DATASET_ALIASES["loc_bench"], split=split, max_rows=max_rows)
    return _clean_rows(
        rows,
        dataset_label=DATASET_ALIASES["loc_bench"],
        slug="loc_bench",
        output_dir=output_dir,
        extensions=SUPPORTED_EXTENSIONS,
        preserve_function_fields=True,
    )


def load_swebench_multimodal(
    output_dir: Path = DATA_DIR,
    split: str = "dev",
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Download and clean SWE-bench/SWE-bench_Multimodal with multi-language patch support."""
    rows = _load_hf_rows(DATASET_ALIASES["swebench_multimodal"], split=split, max_rows=max_rows)
    return _clean_rows(
        rows,
        dataset_label=DATASET_ALIASES["swebench_multimodal"],
        slug="swebench_multimodal",
        output_dir=output_dir,
        extensions=SUPPORTED_EXTENSIONS,
    )


def load_swe_polybench(
    output_dir: Path = DATA_DIR,
    split: str = "test",
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Download and clean AmazonScience/SWE-PolyBench with multi-language patch support."""
    rows = _load_hf_rows(DATASET_ALIASES["swe_polybench"], split=split, max_rows=max_rows)
    return _clean_rows(
        rows,
        dataset_label=DATASET_ALIASES["swe_polybench"],
        slug="swe_polybench",
        output_dir=output_dir,
        extensions=SUPPORTED_EXTENSIONS,
    )


def download_dataset(
    dataset: str = "swebench_lite",
    output_dir: Path = DATA_DIR,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Dispatch dataset download/cleaning by CLI dataset key."""
    loaders = {
        "swebench_lite": lambda: download_and_clean(output_dir=output_dir),
        "swebench_verified": lambda: load_swebench_verified(output_dir=output_dir, max_rows=max_rows),
        "swebench_extra": lambda: load_swebench_extra(output_dir=output_dir, max_rows=max_rows),
        "loc_bench": lambda: load_loc_bench(output_dir=output_dir, max_rows=max_rows),
        "swebench_multimodal": lambda: load_swebench_multimodal(output_dir=output_dir, max_rows=max_rows),
        "swe_polybench": lambda: load_swe_polybench(output_dir=output_dir, max_rows=max_rows),
    }
    if dataset not in loaders:
        raise ValueError(f"Unsupported dataset '{dataset}'. Choose from: {', '.join(loaders)}")
    return loaders[dataset]()


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download and clean bug localization datasets.")
    parser.add_argument(
        "--dataset",
        choices=list(DATASET_ALIASES.keys()),
        default="swebench_lite",
        help="Dataset preset to download and clean.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DATA_DIR,
        help="Directory where cleaned JSON and summaries are saved.",
    )
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="Optional maximum number of rows to load (useful for large datasets like swebench_extra).",
    )
    return parser.parse_args(argv)


if __name__ == "__main__":
    args = _parse_args()
    stats = download_dataset(dataset=args.dataset, output_dir=args.output_dir, max_rows=args.max_rows)
    print(json.dumps(stats, indent=2))
