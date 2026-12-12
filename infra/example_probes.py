"""Probes on one hidden state per function (the assistant turn).

`ProbeFitting` fits them from extracted hidden states; `LinearProbe` saves and loads them.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from infra import paths
from infra.data import Manifest
from infra.experiment import fingerprint
from infra.inputs import input_file, name_of
from infra.models import Model
from infra.stats import at_quantile, auc


@dataclass(frozen=True)
class HiddenStates:
    """A model's hidden states under one prompt: for every function, the state of each layer at one token."""

    name: str  # the file they were read from, for messages
    eids: np.ndarray  # the function of each row of `states`
    states: np.ndarray  # float32 [functions, layers + 1, width]: the embedding output, then layer 0, 1, ...

    @classmethod
    def load(cls, dataset: str, model: Model, prompt: str) -> HiddenStates:
        """Load saved hidden states, checking float32 3D shape, distinct integer eids, and finiteness."""
        path = paths.hidden_states(dataset, model, prompt)
        with np.load(input_file(path)) as saved:
            states, eids = saved["H"], saved["eid"]
        name = name_of(path)
        if states.dtype != np.float32 or states.ndim != 3:
            raise ValueError(f"{name}: H is {states.dtype} with {states.ndim} axes, expected float32 "
                             "[functions, layers + 1, width]")
        distinct = len(set(eids.tolist()))
        if eids.dtype.kind not in "iu" or distinct != len(eids) or len(eids) != len(states):
            raise ValueError(f"{name}: {len(eids)} eids of type {eids.dtype}, {distinct} distinct, for "
                             f"{len(states)} rows of H; expected one integer eid per row, none twice")
        if not np.isfinite(states).all():
            raise ValueError(f"{name}: {np.sum(~np.isfinite(states))} values of H are not finite")
        return cls(name, eids, states)

    @property
    def layers(self) -> int:
        """How many layers the model has (the embedding output not counted)."""
        return self.states.shape[1] - 1

    def at(self, layer: int, functions: Manifest) -> np.ndarray:
        """The float32 states of layer `layer` of `functions`, in their order."""
        row_of = {eid: row for row, eid in enumerate(self.eids.tolist())}
        missing = [function["eid"] for function in functions if function["eid"] not in row_of]
        if missing:
            raise ValueError(f"{self.name}: {len(missing)} of {len(functions)} functions have no state "
                             f"(eids {missing[:5]}...)")
        return self.states[[row_of[function["eid"]] for function in functions], layer + 1]


@dataclass(frozen=True)
class ProbeFitting:
    """How a probe on the assistant turn is fitted: a standard scaler and a logistic regression (L2, lbfgs)
    on one layer's hidden state, layer and C chosen by validation AUC (docs/METHODS.md, "Probes on the
    assistant turn")."""

    layers_each_side: int  # when searching around a given layer, try this many layers on each side
    C_candidates: tuple[float, ...]  # lbfgs's inverse regularisation strengths, tried in this order
    max_iterations: int  # of lbfgs
    folds: int  # the out-of-fold scores of the fixed training functions come from this many folds ...
    fold_seed: int  # ... of the training groups, shuffled with this seed
    threshold_quantile: float  # the threshold is this quantile of the out-of-fold scores

    def fit(self, hidden: HiddenStates, functions: Manifest, around: int | None = None) -> FittedProbe:
        """Fit a probe on the training functions of `functions` (the eligible ones) across all layers (or
        around `around` when provided) and every C, keep the one of best validation AUC, and score the test
        functions with it and the fixed training functions out of fold."""
        train, validation, test = functions.train(), functions.where(split="validation"), functions.test()
        if around is None:
            layer_range = range(hidden.layers)
        else:
            layer_range = range(max(0, around - self.layers_each_side),
                                min(hidden.layers, around + self.layers_each_side + 1))
        best, trials = None, []
        for layer in layer_range:
            states = hidden.at(layer, train)
            scaler = StandardScaler().fit(states)  # one per layer, fitted on the training functions only
            scaled = scaler.transform(states)
            scaled_validation = scaler.transform(hidden.at(layer, validation))
            for C in self.C_candidates:
                model = LogisticRegression(C=C, max_iter=self.max_iterations).fit(scaled, train.labels)
                validation_auc = auc(validation.labels, model.decision_function(scaled_validation))
                trials.append([layer, C, validation_auc])
                if best is None or validation_auc > best[0]:  # strictly better: a tie keeps the earlier
                    best = (validation_auc, layer, C, scaler, model)
        validation_auc, layer, C, scaler, model = best
        out_of_fold = self._out_of_fold(hidden.at(layer, train), train, C)
        probe = LinearProbe(eids=np.array([row["eid"] for row in test]),
                            test_scores=model.decision_function(scaler.transform(hidden.at(layer, test))),
                            threshold=at_quantile(out_of_fold, self.threshold_quantile),
                            out_of_fold=out_of_fold, weights=model.coef_, bias=model.intercept_,
                            mean=scaler.mean_, scale=scaler.scale_)
        return FittedProbe(layer=layer, C=C, validation_auc=validation_auc, trials=trials, probe=probe)

    def _out_of_fold(self, states: np.ndarray, train: Manifest, C: float) -> np.ndarray:
        """The scores of the fixed training functions, fold by fold: the distinct training groups, sorted,
        are split into folds, and the fixed functions of each fold's groups are scored by a scaler and a
        probe (of `C`, on `states`, the chosen layer's) fitted on the other training functions."""
        labels = train.labels
        scores = []
        for out in train.held_out_folds(self.folds, self.fold_seed):
            scaler = StandardScaler().fit(states[~out])  # fitted anew for every fold
            model = LogisticRegression(C=C, max_iter=self.max_iterations)
            model.fit(scaler.transform(states[~out]), labels[~out])
            scores.append(model.decision_function(scaler.transform(states[out & (labels == 0)])))
        return np.concatenate(scores)

    def to_json(self) -> dict:
        """The fitting as a result file records it."""
        return asdict(self)


@dataclass(frozen=True)
class FittedProbe:
    """One probe fitted on one model's hidden states: the layer and C chosen, the validation AUCs they were
    chosen by, and the probe."""

    layer: int
    C: float
    validation_auc: float  # of the chosen layer and C
    trials: list[list]  # [layer, C, validation AUC] of every candidate, in the order tried
    probe: LinearProbe


@dataclass(frozen=True)
class LinearProbe:
    """A fitted assistant-turn probe with its test scores, threshold, out-of-fold scores, weights, and scaler."""

    eids: np.ndarray  # the test functions
    test_scores: np.ndarray  # float64, one per test function
    threshold: float  # a function is flagged when its score is above it
    out_of_fold: np.ndarray  # the scores of the fixed training functions, in fold order
    weights: np.ndarray  # of the logistic regression, [1, width]
    bias: np.ndarray  # [1]
    mean: np.ndarray  # of the scaler, per feature
    scale: np.ndarray  # of the scaler, per feature

    @classmethod
    def load(cls, dataset: str, model: Model, prompt: str) -> LinearProbe:
        """Read a saved assistant-turn probe."""
        path = paths.assistant_probe_scores(dataset, model, prompt)
        with np.load(input_file(path)) as saved:
            missing = sorted({"eid", "score", "threshold", "oof_negatives", "w", "b", "mean", "scale"}
                             - set(saved.files))
            if missing:
                raise ValueError(f"{name_of(path)}: missing required arrays {missing}")
            return cls(eids=saved["eid"], test_scores=saved["score"], threshold=float(saved["threshold"]),
                       out_of_fold=saved["oof_negatives"], weights=saved["w"], bias=saved["b"],
                       mean=saved["mean"], scale=saved["scale"])

    def save(self, path: Path, *, layer: int | None = None, C: float | None = None,
             labels: np.ndarray | None = None, oof_eids: np.ndarray | None = None) -> None:
        """Save this fitted probe in the uniform store/assistant/ format."""
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, object] = {
            "eid": self.eids,
            "score": self.test_scores,
            "threshold": np.float64(self.threshold),
            "oof_negatives": self.out_of_fold,
            "w": self.weights,
            "b": self.bias,
            "mean": self.mean,
            "scale": self.scale,
        }
        if layer is not None:
            arrays["layer"] = np.int64(layer)
        if C is not None:
            arrays["C"] = np.float64(C)
        if labels is not None:
            arrays["label"] = labels
        if oof_eids is not None:
            arrays["oof_eids"] = oof_eids
        np.savez(path, **arrays)

    def fingerprints(self) -> dict[str, str]:
        """Field name -> fingerprint of its value: two probes with equal fingerprints hold the same bits."""
        return {field.name: fingerprint(np.asarray(getattr(self, field.name))) for field in fields(self)}
