"""Function means and their intervals from a shared stream of bootstrap indices."""
import numpy as np

from infra.stats.bootstrap import IndexStream
from infra.stats.estimate import Estimate


def mean_ci(values: np.ndarray, *, functions: np.ndarray, stream: IndexStream) -> Estimate:
    """The mean of `values` (one per function; `functions` are their eids in the same order), with a 95%
    percentile interval from the next index matrix of `stream`: each draw is the mean of as many values
    picked with replacement."""
    if (not isinstance(values, np.ndarray) or values.dtype != np.float64 or values.ndim != 1
            or not len(values) or values.shape != np.shape(functions) or not np.isfinite(values).all()):
        raise ValueError("mean_ci needs one finite float64 value per function in a nonempty vector")
    draws = values[stream.indices(len(values))].mean(1)
    return Estimate.from_draws(float(values.mean()), draws, functions)  # the estimate's pairs hold the eids
