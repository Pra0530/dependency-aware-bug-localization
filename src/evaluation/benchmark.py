"""Benchmarking suite comparing IRBaseline, GraphOnly, Zero-Shot HybridAI, and Fine-Tuned HybridAI."""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from src.encoders.semantic_encoder import FINETUNED_DIR, TransformerSemanticEncoder
from src.evaluation.metrics import average_precision, fault_coverage, reciprocal_rank, top_k_hit
from src.graph.dependency_graph import DependencyGraph
from src.ingestion.repo_loader import BugReport, extract_git_history_risk, load_python_files
from src.ranker.hybrid_localizer import GraphOnly, HybridAI, IRBaseline
from src.test_recommender.recommender import TestRecommender


DATA_PATH = Path("data/swebench_lite_clean.json")
REPOS_DIR = Path("data/repos")
EVAL_REPOS = ["psf/requests", "pallets/flask", "pytest-dev/pytest"]


def ensure_repo_cloned(repo_slug: str, repos_dir: Path = REPOS_DIR) -> Path:
    """Shallow-clone a GitHub repo into data/repos/ if not already present."""
    repos_dir.mkdir(parents=True, exist_ok=True)
    local_dir = repos_dir / repo_slug.replace("/", "__")
    if not local_dir.exists():
        url = f"https://github.com/{repo_slug}.git"
        subprocess.run(
            ["git", "clone", "--depth", "50", url, str(local_dir)],
            check=True,
            capture_output=True,
            text=True,
        )
    return local_dir


def evaluate_strategies(records: list[dict[str, Any]], max_per_repo: int = 10) -> dict[str, Any]:
    """Run all 4 strategies on real repositories and aggregate Top-K, MRR, MAP, and Test Reduction."""
    base_dir = Path("models/base_minilm")
    zero_shot_enc = TransformerSemanticEncoder(
        model_name_or_path=str(base_dir) if (base_dir / "config.json").exists() else None
    )
    finetuned_enc = (
        TransformerSemanticEncoder(model_name_or_path=str(FINETUNED_DIR))
        if (FINETUNED_DIR / "config.json").exists()
        else zero_shot_enc
    )

    strategies = {
        "IR / Keyword Only": IRBaseline(),
        "Graph / ML Only": GraphOnly(),
        "Hybrid AI (Zero-Shot)": HybridAI(encoder=zero_shot_enc),
        "Hybrid AI (Fine-Tuned)": HybridAI(encoder=finetuned_enc),
    }

    # Cache repo AST/dependency graph/git history per repo
    repo_cache: dict[str, tuple[dict[str, str], DependencyGraph, dict[str, float]]] = {}
    metrics_acc: dict[str, dict[str, list[float]]] = {
        name: {"top1": [], "top5": [], "top10": [], "mrr": [], "map": [], "test_red": [], "fault_cov": []}
        for name in strategies
    }

    per_repo_counts: dict[str, int] = {}
    evaluated_count = 0

    for rec in records:
        repo = rec["repo"]
        if repo not in EVAL_REPOS:
            continue
        if per_repo_counts.get(repo, 0) >= max_per_repo:
            continue

        if repo not in repo_cache:
            local_dir = ensure_repo_cloned(repo)
            files = load_python_files(local_dir)
            dg = DependencyGraph()
            dg.build_from_ast(files)
            hist = extract_git_history_risk(local_dir, list(files.keys()), max_commits=100)
            repo_cache[repo] = (files, dg, hist)

        files, dg, hist = repo_cache[repo]
        # Keep only ground-truth files that exist in the checked-out repo snapshot
        gt_files = [f for f in rec["ground_truth_files"] if f in files]
        if not gt_files:
            continue

        per_repo_counts[repo] = per_repo_counts.get(repo, 0) + 1
        evaluated_count += 1
        bug = BugReport(bug_id=rec["instance_id"], title_desc=rec["problem_statement"][:1500])

        recommender = TestRecommender()
        recommender.discover_tests(files)

        for name, localizer in strategies.items():
            ranked = localizer.compute_score(bug, files, dg, hist)
            ranked_paths = [r.file_path for r in ranked]
            tests, red_rate = recommender.prioritize_tests(ranked, dg, top_k_files=5)
            rec_test_paths = [t.test_file for t in tests]

            metrics_acc[name]["top1"].append(top_k_hit(ranked_paths, gt_files, 1))
            metrics_acc[name]["top5"].append(top_k_hit(ranked_paths, gt_files, 5))
            metrics_acc[name]["top10"].append(top_k_hit(ranked_paths, gt_files, 10))
            metrics_acc[name]["mrr"].append(reciprocal_rank(ranked_paths, gt_files))
            metrics_acc[name]["map"].append(average_precision(ranked_paths, gt_files))
            metrics_acc[name]["test_red"].append(red_rate)
            metrics_acc[name]["fault_cov"].append(
                fault_coverage(rec_test_paths, rec.get("ground_truth_test_files", []))
            )

    summary = []
    for name, vals in metrics_acc.items():
        summary.append(
            {
                "Strategy": name,
                "Top-1": round(float(np.mean(vals["top1"])) * 100, 2) if vals["top1"] else 0.0,
                "Top-5": round(float(np.mean(vals["top5"])) * 100, 2) if vals["top5"] else 0.0,
                "Top-10": round(float(np.mean(vals["top10"])) * 100, 2) if vals["top10"] else 0.0,
                "MRR": round(float(np.mean(vals["mrr"])), 4) if vals["mrr"] else 0.0,
                "MAP": round(float(np.mean(vals["map"])), 4) if vals["map"] else 0.0,
                "Test Reduction (%)": round(float(np.mean(vals["test_red"])) * 100, 2) if vals["test_red"] else 0.0,
                "Fault Coverage (%)": round(float(np.mean(vals["fault_cov"])) * 100, 2) if vals["fault_cov"] else 0.0,
            }
        )

    return {"evaluated_bugs": evaluated_count, "repos": per_repo_counts, "summary": summary}


def quick_smoke_benchmark() -> dict[str, Any]:
    """Fast CI-friendly benchmark on sample_repo."""
    files = load_python_files("sample_repo")
    dg = DependencyGraph()
    dg.build_from_ast(files)
    bug = BugReport(
        bug_id="SAMPLE-1",
        title_desc="Bearer token expiration check fails in verify_token_signature",
        stack_trace='File "sample_repo/auth_service.py", line 18',
    )
    ranked = HybridAI().compute_score(bug, files, dg)
    recommender = TestRecommender()
    recommender.discover_tests(files)
    tests, red = recommender.prioritize_tests(ranked, dg, top_k_files=2)
    return {
        "evaluated_bugs": 1,
        "top_1_file": ranked[0].file_path if ranked else None,
        "recommended_tests": [t.test_file for t in tests],
        "test_reduction_rate": red,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Run quick CI smoke benchmark on sample_repo")
    parser.add_argument("--max-per-repo", type=int, default=10)
    args = parser.parse_args()

    out_dir = Path("evaluation")
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.quick:
        res = quick_smoke_benchmark()
        print(json.dumps(res, indent=2))
        return

    records = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    res = evaluate_strategies(records, max_per_repo=args.max_per_repo)
    (out_dir / "benchmark_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # Save human-readable markdown report
    lines = [
        "# Benchmark Report: Baseline vs Hybrid AI",
        "",
        f"Evaluated on **{res['evaluated_bugs']}** real open-source bugs across `{res['repos']}`.",
        "",
        "| Strategy | Top-1 (%) | Top-5 (%) | Top-10 (%) | MRR | MAP | Test Reduction (%) | Fault Coverage (%) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in res["summary"]:
        lines.append(
            f"| {row['Strategy']} | {row['Top-1']} | {row['Top-5']} | {row['Top-10']} | "
            f"{row['MRR']} | {row['MAP']} | {row['Test Reduction (%)']} | {row['Fault Coverage (%)']} |"
        )
    (out_dir / "benchmark_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
