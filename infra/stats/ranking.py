"""Pair ranking: how often the vulnerable function scores above its own fix, with its bootstrap interval."""
from __future__ import annotations

import numpy as np

from infra.stats.bootstrap import PairIndices
from infra.stats.estimate import Estimate


def wins(vulnerable: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    """Per pair, 1 when the vulnerable function scores above its fix, 1/2 on a tie, else 0 (as float64); the
    scores are compared in their stored precision."""
    return (vulnerable > fixed) + 0.5 * (vulnerable == fixed)


def win_rate_ci(wins: np.ndarray, *, pair_ids: np.ndarray, boot: PairIndices) -> Estimate:
    """The mean of the per-pair `wins` (pairs in sorted-id order), with a 95% percentile interval from
    resampling pairs with `boot`."""
    if len(pair_ids) != len(wins) or not np.array_equal(pair_ids, np.unique(pair_ids)):
        raise ValueError("win_rate_ci takes one win per pair, the pairs in sorted-id order")
    if len(wins) == 0:
        return Estimate(None, None, 0, np.empty(0), pair_ids)
    draws = wins[boot.indices(len(wins))].mean(1)  # not sum(1) * (1 / n): that differs in the last bit
    return Estimate.from_draws(float(wins.mean()), draws, pair_ids)
