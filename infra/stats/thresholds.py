"""Thresholds: where an example-level score is cut, and which scores lie above the cut."""
from __future__ import annotations

import numpy as np


def exceeds(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Which scores are strictly above `threshold`, compared in the scores' stored precision. The threshold
    must be a Python float: numpy compares float32 scores with it in float32 (as the old code did), but with
    a numpy float64 in float64, which can flip a score next to the threshold."""
    if type(threshold) is not float:
        raise TypeError(f"the threshold must be a Python float, not {type(threshold).__name__}")
    return np.asarray(scores) > threshold


def at_quantile(values: np.ndarray, q: float) -> float:
    """The `q` quantile of `values`, taken as an observed value (numpy's "higher" method)."""
    return float(np.quantile(values, q, method="higher"))


def reaches(scores: np.ndarray, threshold: float) -> np.ndarray:
    """Which scores reach the inclusive cut, compared in the stored precision as in exceeds."""
    if type(threshold) is not float:
        raise TypeError(f"the threshold must be a Python float, not {type(threshold).__name__}")
    return np.asarray(scores) >= threshold


def _best_f1_cut(tp, denominator) -> int:
    """Index of the highest threshold attaining the best F1, given counts at descending cuts."""
    best = 0
    for cut in range(1, len(tp)):
        # Compare exact fractions. Distinct F1 values can round to the same float.
        if int(tp[cut]) * int(denominator[best]) > int(tp[best]) * int(denominator[cut]):
            best = cut
    return best


def f1_maximizing(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    """The highest inclusive threshold maximizing F1, and its F1. Tied scores enter together."""
    labels, scores = np.asarray(labels, bool), np.asarray(scores)
    if scores.ndim != 1 or labels.shape != scores.shape or not len(scores):
        raise ValueError("F1 threshold selection needs one label per score and at least one score")
    order = np.argsort(-scores, kind="stable")
    sorted_scores = scores[order]
    ends = np.r_[np.flatnonzero(sorted_scores[:-1] != sorted_scores[1:]), len(scores) - 1]
    tp = np.cumsum(labels[order], dtype=np.int64)[ends]
    denominator = labels.sum() + ends + 1  # positives + flagged
    best = _best_f1_cut(tp, denominator)
    return float(sorted_scores[ends[best]]), float(2 * tp[best] / denominator[best])
