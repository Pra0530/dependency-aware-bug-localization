"""PR Bot runner calling FastAPI /recommend to generate Top-5 suspects and prioritized pytest targets."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from fastapi.testclient import TestClient

from src.api.app import app


def run_pr_bot(
    repo_path: str,
    pr_title: str,
    pr_body: str = "",
    pr_number: str = "0",
    top_k: int = 5,
    out_dir: Path = Path("evaluation/pr_bot"),
) -> dict:
    """Invoke /recommend via FastAPI TestClient, write markdown PR comment and pytest target list."""
    client = TestClient(app)
    resp = client.post(
        "/recommend",
        json={
            "repo_path": repo_path,
            "bug_id": f"PR-{pr_number}",
            "title_desc": f"{pr_title}\n\n{pr_body}".strip(),
            "strategy": "hybrid",
            "top_k": top_k,
        },
    )
    resp.raise_for_status()
    data = resp.json()

    lines = [
        "### Hybrid AI Bug Localization & Testcase Recommendation",
        "",
        f"**Pull Request:** `PR-{pr_number}` — **CI Test Reduction:** `{data['test_reduction_rate'] * 100:.1f}%`",
        "",
        "#### Top-5 Suspect Files",
        "| Rank | File | Bug Score | Semantic | Dependency | Historical |",
        "|---:|---|---:|---:|---:|---:|",
    ]
    for idx, rf in enumerate(data["ranked_files"][:5], start=1):
        lines.append(
            f"| {idx} | `{rf['file_path']}` | {rf['total_score']:.4f} | "
            f"{rf['semantic_score']:.4f} | {rf['dependency_score']:.4f} | {rf['historical_score']:.4f} |"
        )

    if data.get("ranked_functions"):
        lines.extend(["", "#### Top Function-Level Hotspots", "| Rank | Function Entity | Lines | Score |", "|---:|---|---|---:|"])
        for idx, fn in enumerate(data["ranked_functions"][:5], start=1):
            lines.append(
                f"| {idx} | `{fn['entity_id']}` | L{fn['start_line']}-L{fn['end_line']} | {fn['total_score']:.4f} |"
            )

    test_files = [t["test_file"] for t in data.get("recommended_tests", [])]
    lines.extend(["", "#### Prioritized Regression Tests"])
    if test_files:
        for t in data["recommended_tests"]:
            lines.append(f"- `{t['test_file']}` (priority `{t['priority_score']:.4f}`, impacted by `{', '.join(t['impacted_by'])}`)")
    else:
        lines.append("- No directly impacted test modules; running fallback smoke suite.")

    out_dir.mkdir(parents=True, exist_ok=True)
    comment_path = out_dir / "pr_comment.md"
    targets_path = out_dir / "prioritized_tests.txt"
    comment_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    targets_path.write_text(" ".join(test_files), encoding="utf-8")
    return {"comment_path": str(comment_path), "targets_path": str(targets_path), "recommended_tests": test_files}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-path", default=".")
    parser.add_argument("--pr-title", default="Fix dependency localization")
    parser.add_argument("--pr-body", default="")
    parser.add_argument("--pr-number", default="0")
    parser.add_argument("--top-k", type=int, default=5)
    args = parser.parse_args()
    res = run_pr_bot(args.repo_path, args.pr_title, args.pr_body, args.pr_number, args.top_k)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
