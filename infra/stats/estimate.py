"""What every estimator returns: a point value with its 95% bootstrap interval."""
from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np


@dataclass(frozen=True)
class Estimate:
    """A point estimate, its 95% bootstrap interval, and the draws and pairs behind the interval."""

    value: float | None  # None when the data cannot give one (one class only, no pairs)
    ci95: list[float] | None  # None when no draw is finite
    valid_draws: int
    draws: np.ndarray  # one value per draw, NaN where a draw cannot give one
    pairs: np.ndarray  # the distinct pair ids, in the order the draws refer to

    @classmethod
    def from_draws(cls, value: float | None, draws: np.ndarray, pairs: np.ndarray) -> Estimate:
        """The estimate `value`, with the interval and the number of valid draws of `draws`."""
        ci95, valid_draws = percentile_interval(draws)
        return cls(value, ci95, valid_draws, draws, pairs)

    @classmethod
    def mean_of(cls, estimates: list[Estimate]) -> Estimate:
        """The mean of estimates over the same pairs with as many draws. Average their values and,
        draw by draw, their draws."""
        if not estimates or any(estimate.value is None for estimate in estimates):
            raise ValueError("a mean needs estimates that have a value")
        first = estimates[0]
        for estimate in estimates[1:]:
            if not np.array_equal(estimate.pairs, first.pairs) or len(estimate.draws) != len(first.draws):
                raise ValueError("a mean needs estimates over the same pairs with as many draws")
        value = float(np.mean([estimate.value for estimate in estimates]))
        draws = np.mean([estimate.draws for estimate in estimates], axis=0)
        return cls.from_draws(value, draws, first.pairs)

    def first(self, n: int) -> Estimate:
        """The same estimate with only its first `n` draws, its interval and valid draws taken from those."""
        if len(self.draws) < n:
            raise ValueError(f"the estimate has {len(self.draws)} draws, fewer than {n}")
        ci95, valid_draws = percentile_interval(self.draws[:n])
        return replace(self, ci95=ci95, valid_draws=valid_draws, draws=self.draws[:n])  # a Ratio stays a Ratio

    def p_value(self, null: float) -> tuple[float, int]:
        """The centred two-sided bootstrap p-value against a fixed null and the number of finite draws."""
        if self.value is None:
            raise ValueError("a p-value needs an estimate that has a value")
        return centred_p_value(self.value, self.draws, null)

    def to_json(self) -> dict:
        """The estimate as a result row stores it."""
        return {"value": self.value, "ci95": self.ci95, "valid_draws": self.valid_draws}


def percentile_interval(draws: np.ndarray, tail: float = 0.025) -> tuple[list[float] | None, int]:
    """The percentile interval of the finite draws that leaves `tail` of them on each side (95% by default;
    None if no draw is finite), and how many are finite."""
    finite = draws[np.isfinite(draws)]
    interval = np.quantile(finite, [tail, 1 - tail]).tolist() if len(finite) else None
    return interval, len(finite)


def centred_p_value(value: float, draws: np.ndarray, null: float) -> tuple[float, int]:
    """The share of finite draws at least as far from the estimate as the null is, adding one to both
    counts. Return the two-sided p-value and the number of finite draws."""
    finite = draws[np.isfinite(draws)]
    p = float((1 + np.sum(np.abs(finite - value) >= abs(value - null))) / (len(finite) + 1))
    return p, len(finite)
