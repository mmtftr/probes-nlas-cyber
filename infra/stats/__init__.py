"""Statistics: AUC, rates and pair ranking with their bootstrap intervals, the strategies behind those, paired
differences and the families they are corrected for, and thresholds."""
from infra.stats.auc import auc, auc_ci
from infra.stats.bootstrap import PairIndices, PairWeights, SharedFunctionIndices
from infra.stats.estimate import Estimate
from infra.stats.means import mean_ci
from infra.stats.paired import Delta, Family
from infra.stats.ranking import win_rate_ci, wins
from infra.stats.rates import Ratio, count_ci, rate_ci, ratio_ci
from infra.stats.thresholds import at_quantile, exceeds, f1_maximizing, reaches
