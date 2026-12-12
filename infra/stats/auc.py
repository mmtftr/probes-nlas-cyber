"""ROC AUC, and its pair-bootstrap interval."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score

from infra.stats.bootstrap import PairIndices, PairWeights
from infra.stats.estimate import Estimate


def auc(labels: np.ndarray, scores: np.ndarray) -> float | None:
    """sklearn's ROC AUC of the scores as float64, or None when the labels hold one class only."""
    return float(roc_auc_score(labels, np.asarray(scores, float))) if len(np.unique(labels)) == 2 else None


def mann_whitney_matrix(labels: np.ndarray, scores: np.ndarray, pair_index: np.ndarray, k: int) -> np.ndarray:
    """Pair-by-pair Mann-Whitney counts: entry [i, j] counts, over every positive of pair i and every
    negative of pair j, 1 when the positive scores higher and 1/2 when they tie. The AUC of a resample that
    weights pair i by w[i] is then w @ M @ w over (positives weighted by w) * (negatives weighted by w).
    `labels` must be a bool array.
    """
    matrix = np.zeros((k, k))
    positives = np.flatnonzero(labels)
    for j in range(k):
        negatives = np.sort(scores[(pair_index == j) & ~labels])
        below = np.searchsorted(negatives, scores[positives], "left")  # negatives below each positive
        below_or_tied = np.searchsorted(negatives, scores[positives], "right")
        matrix[:, j] = np.bincount(pair_index[positives], weights=(below + below_or_tied) * 0.5, minlength=k)
    return matrix


def auc_ci(labels: np.ndarray, scores: np.ndarray, *, pair_ids: np.ndarray, boot: PairWeights | PairIndices,
           point: str = "sklearn") -> Estimate:
    """AUC of the scores as float64, with a 95% percentile interval from resampling whole pairs with `boot`
    (either class: each gives every pair a weight per draw).
    The value is sklearn's AUC, or with `point="mann-whitney"` the Mann-Whitney matrix's with every pair
    weighted 1. The old scripts differ in which point they report, and each experiment states its own."""
    if point not in ("sklearn", "mann-whitney"):
        raise ValueError(f"no point {point!r}: the points are 'sklearn' and 'mann-whitney'")
    labels = np.asarray(labels, bool)
    scores = np.asarray(scores, float)
    pairs, pair_index = boot.index(pair_ids)
    k = len(pairs)
    positives = np.bincount(pair_index, weights=labels, minlength=k)  # per pair
    negatives = np.bincount(pair_index, weights=~labels, minlength=k)
    w = boot.weights(k)
    matrix = mann_whitney_matrix(labels, scores, pair_index, k)
    with np.errstate(invalid="ignore", divide="ignore"):  # a draw with no positive or no negative is NaN
        draws = np.einsum("bi,ij,bj->b", w, matrix, w, optimize=True) / ((w @ positives) * (w @ negatives))
    value = auc(labels, scores)
    if value is not None:  # the matrix must give the same AUC as sklearn when every pair has weight 1
        unweighted = matrix.sum() / (positives.sum() * negatives.sum())
        if not abs(unweighted - value) < 1e-10:
            raise ArithmeticError(f"the Mann-Whitney matrix gives AUC {unweighted}, sklearn {value}")
        if point == "mann-whitney":
            value = float(unweighted)
    return Estimate.from_draws(value, draws, pairs)
