"""Resampling strategies: what draws the bootstrap resamples, written down as one named class each.
PairIndices starts a new generator for every estimate and draws indices of pairs in sorted-id order.
SharedFunctionIndices draws the same kind of matrix for functions with one generator for a whole stage."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _check_draws(draws: int):
    if draws <= 0:
        raise ValueError(f"resampling needs a positive number of draws, got {draws}")


@dataclass(frozen=True)
class PairWeights:
    """Resample whole pairs: each draw gives every pair a multinomial count (summing to the number of
    pairs), from a fresh generator per estimate, over the pairs in sorted-id order."""

    seed: int
    draws: int
    order: str = "sorted pair ids"

    def __post_init__(self):
        _check_draws(self.draws)
        if self.order != "sorted pair ids":
            raise ValueError(f"PairWeights: unknown order {self.order!r} (only 'sorted pair ids' exists)")

    def index(self, pair_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The distinct pairs in sorted order, and for each item the index of its pair in that order."""
        return np.unique(pair_ids, return_inverse=True)

    def weights(self, k: int) -> np.ndarray:
        """`draws` weight vectors over k pairs, shape (draws, k), as floats."""
        return np.random.default_rng(self.seed).multinomial(k, np.ones(k) / k, size=self.draws).astype(float)

    def to_json(self) -> dict:
        """The strategy as a result file records it."""
        return {"strategy": "PairWeights", "seed": self.seed, "draws": self.draws, "cluster": "pair_id",
                "order": self.order, "interval": "percentile 95%"}


@dataclass(frozen=True)
class PairIndices:
    """Resample pairs: each draw picks as many pairs as there are, uniformly with replacement, from a fresh
    generator per estimate, over the pairs in sorted-id order."""

    seed: int
    draws: int

    def __post_init__(self):
        _check_draws(self.draws)

    def index(self, pair_ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The sorted pairs and the position of each item's pair among them."""
        return np.unique(pair_ids, return_inverse=True)

    def indices(self, n: int) -> np.ndarray:
        """`draws` resamples of the positions 0..n-1 of n pairs, shape (draws, n)."""
        return np.random.default_rng(self.seed).integers(0, n, size=(self.draws, n))

    def weights(self, k: int) -> np.ndarray:
        """How often each draw picks each of k pairs, shape (draws, k), as floats: the same resamples as
        `indices`, in the form `auc_ci` takes."""
        return np.array([np.bincount(draw, minlength=k) for draw in self.indices(k)], float).reshape(self.draws, k)

    def to_json(self) -> dict:
        """The strategy as a result file records it."""
        return {"strategy": "PairIndices", "seed": self.seed, "draws": self.draws, "cluster": "pair_id",
                "order": "sorted pair ids", "interval": "percentile 95%"}


class IndexStream:
    """One random generator that hands out index matrices one after another. A matrix depends on how many
    were taken before it and on their sizes, so whoever draws from a stream must draw in a fixed order.
    A strategy starts one (`start()`) for each analysis whose groups share it."""

    def __init__(self, seed: int, draws: int):
        _check_draws(draws)
        self._generator = np.random.default_rng(seed)
        self.draws = draws
        self.taken = 0  # how many matrices have been handed out

    def indices(self, n: int) -> np.ndarray:
        """The next matrix: `draws` resamples of the positions 0..n-1 of n items, shape (draws, n)."""
        if n < 1:
            raise ValueError(f"cannot resample {n} items")
        self.taken += 1
        return self._generator.integers(0, n, size=(self.draws, n))


@dataclass(frozen=True)
class SharedFunctionIndices:
    """Resample functions: each draw picks as many functions as the group has, uniformly with
    replacement. ONE generator serves every estimate of a stage: an estimate's draws depend on how many
    estimates were made before it and on their sizes, so the order of the stage's loops is part of
    every interval."""

    seed: int
    draws: int

    def __post_init__(self):
        _check_draws(self.draws)

    def start(self) -> IndexStream:
        """A new stream at `seed`. Call it once, at the top of a stage."""
        return IndexStream(self.seed, self.draws)

    def to_json(self) -> dict:
        """The strategy as a result file records it."""
        return {"strategy": "SharedFunctionIndices", "seed": self.seed, "draws": self.draws,
                "cluster": "function", "order": "one generator for the stage, in the order of its loops",
                "interval": "percentile 95%"}
