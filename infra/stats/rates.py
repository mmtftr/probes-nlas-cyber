"""Ratios of counts, including rates such as TPR and FPR, with their pair-bootstrap intervals."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from infra.stats.bootstrap import PairWeights
from infra.stats.estimate import Estimate, percentile_interval


@dataclass(frozen=True)
class Ratio(Estimate):
    """A ratio of two sums with its interval, and the two sums."""

    numerator: int
    denominator: int

    def to_json(self) -> dict:
        """The ratio as a result row stores it."""
        return {**super().to_json(), "numerator": self.numerator, "denominator": self.denominator}


def ratio_ci(numerator: np.ndarray, denominator: np.ndarray, *, pair_ids: np.ndarray,
             boot: PairWeights) -> Ratio:
    """The sum of `numerator` over the sum of `denominator` (one count per item in each), with a 95%
    percentile interval from resampling whole pairs with `boot`."""
    pairs, pair_index = boot.index(pair_ids)
    k = len(pairs)
    above = np.bincount(pair_index, weights=numerator, minlength=k)  # each pair's sum
    below = np.bincount(pair_index, weights=denominator, minlength=k)
    w = boot.weights(k)
    with np.errstate(invalid="ignore", divide="ignore"):  # a draw whose denominator is 0 is not finite
        draws = (w @ above) / (w @ below)
    value = float(above.sum() / below.sum()) if below.sum() else None
    ci95, valid_draws = percentile_interval(draws)
    return Ratio(value, ci95, valid_draws, draws, pairs, int(above.sum()), int(below.sum()))


def rate_ci(hits: np.ndarray, among: np.ndarray, *, pair_ids: np.ndarray, boot: PairWeights) -> Ratio:
    """The share of the `among` items that are `hits` (both bool arrays), with a 95% percentile interval from
    resampling whole pairs with `boot`."""
    return ratio_ci(hits & among, among, pair_ids=pair_ids, boot=boot)


def count_ci(counts: np.ndarray, *, pair_ids: np.ndarray, boot: PairWeights) -> Estimate:
    """The sum of integer counts, with a 95% percentile interval from resampling whole pairs."""
    counts = np.asarray(counts)
    if counts.dtype.kind not in "iu" or counts.ndim != 1 or counts.shape != np.shape(pair_ids):
        raise ValueError("count_ci needs one integer count per item and its pair id")
    pairs, index = boot.index(pair_ids)
    totals = np.bincount(index, weights=counts, minlength=len(pairs))
    draws = boot.weights(len(pairs)) @ totals
    return Estimate.from_draws(int(counts.sum()), draws, pairs)
