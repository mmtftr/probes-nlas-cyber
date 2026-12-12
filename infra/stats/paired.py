"""Paired comparisons: the difference of two estimates drawn over the same pairs, its bootstrap test, and the
family of comparisons its p-value and interval are corrected for."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from infra.stats.estimate import Estimate, centred_p_value, percentile_interval


@dataclass(frozen=True)
class Family:
    """A set of comparisons corrected together; its size is declared before any of them is computed."""

    name: str
    size: int

    @property
    def key(self) -> str:
        """How the family is named in gate keys: its name."""
        return self.name

    @property
    def tail(self) -> float:
        """Each tail of a family-wide 95% interval: 2.5% shared among the comparisons (Bonferroni)."""
        return 0.025 / self.size

    def bonferroni(self, p: float) -> float:
        """A p-value corrected for every comparison of the family."""
        return min(1.0, self.size * p)

    def to_json(self) -> dict:
        """The family as a result file records it."""
        return {"name": self.name, "size": self.size, "correction": "Bonferroni"}


@dataclass(frozen=True)
class Delta:
    """The paired difference a - b of two estimates made over the same pairs with the same draws.
    `unpaired` compares two groups of functions drawn independently."""

    value: float  # the difference of the two point estimates
    draws: np.ndarray  # a's draws minus b's, draw by draw; NaN where either is

    @classmethod
    def of(cls, a: Estimate, b: Estimate) -> Delta:
        """a - b, after checking that both have a value and were drawn over the same pairs, as often."""
        if a.value is None or b.value is None:
            raise ValueError("a difference needs two estimates that have a value")
        if not np.array_equal(a.pairs, b.pairs) or len(a.draws) != len(b.draws):
            raise ValueError(f"a difference needs two estimates over the same pairs with as many draws, not "
                             f"over {len(a.pairs)} and {len(b.pairs)} pairs with {len(a.draws)} and "
                             f"{len(b.draws)} draws")
        return cls(a.value - b.value, a.draws - b.draws)

    @classmethod
    def against(cls, a: Estimate, constant: float) -> Delta:
        """Subtract a fixed number such as chance from the estimate and from every draw."""
        if a.value is None:
            raise ValueError("a difference needs an estimate that has a value")
        return cls(a.value - constant, a.draws - constant)

    @classmethod
    def unpaired(cls, a: Estimate, b: Estimate) -> Delta:
        """a - b for two estimates over DIFFERENT functions, each resampled with its own index matrix: the
        difference of the two values, and draw by draw the difference of their draws. The two must have a
        value and as many draws; their units are not compared."""
        if a.value is None or b.value is None or len(a.draws) != len(b.draws):
            raise ValueError("an unpaired difference needs two values and as many draws for each")
        return cls(a.value - b.value, a.draws - b.draws)

    def p_value(self) -> tuple[float, int]:
        """The two-sided bootstrap p-value of no difference, and how many draws are finite: the share of
        finite draws at least as far from the point difference as it is from 0, one added to both counts."""
        return centred_p_value(self.value, self.draws, null=0.0)

    def p_sign(self) -> float:
        """The two-sided bootstrap p-value of the difference's sign: min(1, 2 * (1 + k) / (1 + n)) for n
        finite draws, k the smaller of two counts: the draws at or below 0, and the draws at or above 0."""
        finite = self.draws[np.isfinite(self.draws)]
        smaller = min(np.sum(finite <= 0), np.sum(finite >= 0))
        return float(min(1, 2 * (1 + smaller) / (len(finite) + 1)))

    def with_interval(self) -> dict:
        """The difference with the 95% interval of all its draws, for a comparison nobody tests."""
        ci95, valid_draws = percentile_interval(self.draws)
        return {"value": self.value, "ci95": ci95, "valid_draws": valid_draws}

    def with_unadjusted_tests(self) -> dict:
        """The difference with the 95% interval of all its draws and both p-values, neither corrected: for
        a comparison that belongs to no family."""
        ci95, valid_draws = percentile_interval(self.draws)
        return {"value": self.value, "ci95": ci95, "p_raw": self.p_value()[0], "p_sign": self.p_sign(),
                "valid_draws": valid_draws}

    def with_p_value(self, family: Family, *, interval_draws: int) -> dict:
        """The difference with the 95% interval of its first `interval_draws` draws, and the p-value of all
        its draws, raw and corrected for `family`."""
        ci95, _ = percentile_interval(self.first(interval_draws).draws)
        p, valid_draws = self.p_value()
        return {"value": self.value, "ci95": ci95, "p_raw": p, "p_bonferroni": family.bonferroni(p),
                "p_resamples": len(self.draws), "p_valid_draws": valid_draws}

    def with_family_interval(self, family: Family, *, interval_draws: int) -> dict:
        """The difference with two intervals of its first `interval_draws` draws: the 95% one, and the wider
        one that is 95% for every comparison of `family` at once."""
        first = self.first(interval_draws).draws
        ci95, valid_draws = percentile_interval(first)
        ci_family, _ = percentile_interval(first, tail=family.tail)
        return {"value": self.value, "ci95": ci95, "ci_family": ci_family, "valid_draws": valid_draws}

    def first(self, n: int) -> Delta:
        """The same difference over its first `n` draws."""
        if len(self.draws) < n:
            raise ValueError(f"the difference has {len(self.draws)} draws, fewer than {n}")
        return Delta(self.value, self.draws[:n])
