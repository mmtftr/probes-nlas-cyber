"""The shared code of the experiments: data, models, heads, statistics, result tables and the runner."""
import os
import sys

# One BLAS thread, set before numpy is first imported: fitted scanners and some float sums depend on it.
# This is why the imports below come after it.
_THREADS = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
if "numpy" in sys.modules and any(os.environ.get(name) != "1" for name in _THREADS):
    raise ImportError("import infra before numpy, or set " + ", ".join(_THREADS) + " to 1")
for _name in _THREADS:
    os.environ[_name] = "1"

from infra.data import Manifest
from infra.experiment import Experiment, GateError, StaleResult, close, equal, fingerprint, gate, stage
from infra.heads import Head
from infra.models import MODELS, Model
from infra.results import Table
from infra.scores import FunctionScores, SplitScores, TokenScores
from infra.tokens import TokenTable
