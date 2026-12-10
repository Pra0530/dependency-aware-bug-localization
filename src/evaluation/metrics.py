"""Metrics: Top-K Accuracy, MRR, MAP, Test Reduction Rate, and Fault Coverage."""

from __future__ import annotations

from typing import Sequence


def top_k_hit(ranked_files: Sequence[str], ground_truth: Sequence[str], k: int) -> float:
    """Return 1.0 if any ground-truth file appears in the top-K predictions, else 0.0."""
    gt = set(ground_truth)
    return 1.0 if any(f in gt for f in ranked_files[:k]) else 0.0


def reciprocal_rank(ranked_files: Sequence[str], ground_truth: Sequence[str]) -> float:
    """Return 1 / rank (1-indexed) of the first ground-truth file, or 0.0."""
    gt = set(ground_truth)
    for idx, f in enumerate(ranked_files, start=1):
        if f in gt:
            return 1.0 / idx
    return 0.0


def average_precision(ranked_files: Sequence[str], ground_truth: Sequence[str]) -> float:
    """Compute Average Precision (AP) for a single bug query."""
    gt = set(ground_truth)
    if not gt:
        return 0.0
    hits = 0
    sum_prec = 0.0
    for idx, f in enumerate(ranked_files, start=1):
        if f in gt:
            hits += 1
            sum_prec += hits / idx
    return sum_prec / len(gt)


def fault_coverage(recommended_tests: Sequence[str], ground_truth_tests: Sequence[str]) -> float:
    """Return fraction of ground-truth test files covered by recommended tests (or 1.0 if gt empty)."""
    gt = set(ground_truth_tests)
    if not gt:
        return 1.0
    rec = set(recommended_tests)
    # Match exact or suffix (handles relative path differences)
    covered = sum(1 for g in gt if any(r == g or r.endswith(g) or g.endswith(r) for r in rec))
    return covered / len(gt)
