"""Metrics: Top-K Accuracy, MRR, MAP, Test Reduction Rate, Fault Coverage, and Statistical Significance."""

from __future__ import annotations

import math
from typing import Any, Sequence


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


def wilcoxon_signed_rank_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
) -> dict[str, Any]:
    """Run two-sided Wilcoxon signed-rank test comparing paired per-bug scores (A vs B).

    Uses ``scipy.stats.wilcoxon`` when available, with a pure-Python normal-approximation
    fallback. Returns statistic, p_value, mean_diff, n_pairs, n_nonzero, and significance flag.
    """
    if len(scores_a) != len(scores_b):
        raise ValueError(f"Paired score sequences must have equal length ({len(scores_a)} != {len(scores_b)})")

    n_pairs = len(scores_a)
    if n_pairs == 0:
        return {
            "statistic": None,
            "p_value": 1.0,
            "mean_diff": 0.0,
            "n_pairs": 0,
            "n_nonzero": 0,
            "significant_at_0_05": False,
        }

    diffs = [float(a) - float(b) for a, b in zip(scores_a, scores_b)]
    mean_diff = sum(diffs) / n_pairs
    nonzero_diffs = [d for d in diffs if abs(d) > 1e-12]
    n_nonzero = len(nonzero_diffs)

    if n_nonzero == 0:
        return {
            "statistic": 0.0,
            "p_value": 1.0,
            "mean_diff": round(mean_diff, 6),
            "n_pairs": n_pairs,
            "n_nonzero": 0,
            "significant_at_0_05": False,
        }

    stat: float | None = None
    p_value: float = 1.0
    try:
        from scipy.stats import wilcoxon

        res = wilcoxon(scores_a, scores_b, alternative="two-sided")
        stat = float(res.statistic)
        p_value = float(res.pvalue)
        if math.isnan(p_value):
            p_value = 1.0
    except ImportError:
        # Pure-Python normal-approximation Wilcoxon signed-rank fallback
        ranked = sorted(((abs(d), 1 if d > 0 else -1) for d in nonzero_diffs), key=lambda x: x[0])
        ranks: list[float] = [0.0] * n_nonzero
        i = 0
        while i < n_nonzero:
            j = i
            while j + 1 < n_nonzero and ranked[j + 1][0] == ranked[i][0]:
                j += 1
            avg_rank = (i + 1 + j + 1) / 2.0
            for k in range(i, j + 1):
                ranks[k] = avg_rank
            i = j + 1
        w_pos = sum(r for r, (_, sgn) in zip(ranks, ranked) if sgn > 0)
        w_neg = sum(r for r, (_, sgn) in zip(ranks, ranked) if sgn < 0)
        stat = min(w_pos, w_neg)
        mean_w = n_nonzero * (n_nonzero + 1) / 4.0
        var_w = n_nonzero * (n_nonzero + 1) * (2 * n_nonzero + 1) / 24.0
        if var_w > 0:
            z = abs(stat - mean_w) / math.sqrt(var_w)
            p_value = math.erfc(z / math.sqrt(2.0))
        else:
            p_value = 1.0

    return {
        "statistic": round(stat, 4) if stat is not None else None,
        "p_value": round(p_value, 6),
        "mean_diff": round(mean_diff, 6),
        "n_pairs": n_pairs,
        "n_nonzero": n_nonzero,
        "significant_at_0_05": bool(p_value < 0.05),
    }
