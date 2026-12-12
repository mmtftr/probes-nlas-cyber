"""A steering run as the GPU job saved it: its record, its checks and the model's answers under every
direction. Nothing here runs a model."""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.special import expit, logsumexp

from infra import paths
from infra.inputs import input_file
from infra.models import Model


@dataclass(frozen=True)
class SteeredAnswers:
    """What a model answered under one steering direction: for every alpha (rows) and steered function
    (columns), P(yes) recomputed here from the saved log-probabilities of the yes and the no tokens, and
    beside it what the GPU run computed itself (`saved_*`). The two differ in the last bits."""
    alphas: tuple[float, ...]
    eids: np.ndarray               # the steered functions, subset after subset
    subset: np.ndarray             # the name of each function's subset
    p_yes: np.ndarray              # P(yes) / (P(yes) + P(no)): expit(lse(yes) - lse(no))
    next_token_p_yes: np.ndarray   # the probability that the next token is a yes token: exp(lse(yes))
    yes_no_mass: np.ndarray        # next_token_p_yes + exp(lse(no))
    saved_p_yes: np.ndarray        # the three above as the GPU run saved them
    saved_next_token_p_yes: np.ndarray
    saved_yes_no_mass: np.ndarray
    yes_ids: tuple[int, ...]
    no_ids: tuple[int, ...]

    @classmethod
    def load(cls, model: Model, direction: str, subsets: tuple[str, ...]) -> SteeredAnswers:
        """Read the saved arrays, check their axes, and recompute the three readouts from the log-probs."""
        path = paths.steered_answers(model, direction)
        z = cls.checked_arrays(path, subsets)
        ly, ln = logsumexp(z["yes_lp"], axis=-1), logsumexp(z["no_lp"], axis=-1)
        with np.errstate(over="ignore"):
            p = expit(ly - ln)
            raw = np.exp(ly)
            mass = raw + np.exp(ln)
        if not np.isfinite(mass).all():
            raise ValueError(f"{path.name}: the recomputed yes+no mass must be finite")
        return cls(tuple(z["alphas"].tolist()), z["eids"], np.asarray(subsets)[z["subset_index"]],
                   p, raw, mass, z["p_yes"], z["p_yes_raw"], z["mass"],
                   tuple(z["yes_ids"].tolist()), tuple(z["no_ids"].tolist()))

    @staticmethod
    def checked_arrays(path, subsets):
        integers = ("eids", "subset_index", "yes_ids", "no_ids", "top1_id")
        cells = ("p_yes", "p_yes_raw", "p_no_raw", "mass", "top1_lp", "top1_id")
        with np.load(input_file(path), allow_pickle=False) as saved:
            if set(saved.files) != set((*integers, *cells, "alphas", "yes_lp", "no_lp")):
                raise ValueError(f"{path.name}: expected the 13 steering arrays")
            try:
                z = dict(saved)
            except ValueError as error:
                raise ValueError(f"{path.name}: expected numeric arrays") from error
        for name, values in z.items():
            if name in integers:
                if values.dtype.kind != "i":
                    raise ValueError(f"{path.name}: {name} must hold signed integers")
            elif values.dtype != np.float64:
                raise ValueError(f"{path.name}: {name} must hold float64 values")
            if not np.isfinite(values).all():
                raise ValueError(f"{path.name}: non-finite value in {name}")
        alphas, eids, index = z["alphas"], z["eids"], z["subset_index"]
        yes, no = z["yes_ids"], z["no_ids"]
        if any(a.ndim != 1 for a in (alphas, eids, index, yes, no)) or eids.shape != index.shape:
            raise ValueError(f"{path.name}: expected vectors of alphas, functions, subsets and token ids")
        shape = (len(alphas), len(eids))
        if (any(z[name].shape != shape for name in cells) or z["yes_lp"].shape != (*shape, len(yes))
                or z["no_lp"].shape != (*shape, len(no))):
            raise ValueError(f"{path.name}: the answer shapes must match the alpha, function and token axes")
        if 0.0 not in alphas or (alphas[1:] <= alphas[:-1]).any():
            raise ValueError(f"{path.name}: alphas must increase strictly and include zero")
        if (index[1:] < index[:-1]).any() or not np.array_equal(np.unique(index), np.arange(len(subsets))):
            raise ValueError(f"{path.name}: functions must cover the subsets in order")
        if ((index[1:] == index[:-1]) & (eids[1:] <= eids[:-1])).any():
            raise ValueError(f"{path.name}: functions must be in eid order within each subset")
        if not len(yes) or not len(no) or np.intersect1d(yes, no).size:
            raise ValueError(f"{path.name}: yes and no token ids must be nonempty and disjoint")
        return z

    def of(self, readout: str, alpha: float, subset: str | None = None) -> np.ndarray:
        """One readout at alpha, for the functions of subset in eid order, or for all functions."""
        if readout not in ("p_yes", "next_token_p_yes", "yes_no_mass", "saved_p_yes"):
            raise ValueError(f"unknown readout {readout!r}")
        row = self.alphas.index(alpha)
        if subset is not None and subset not in self.subset:
            raise ValueError(f"unknown subset {subset!r}")
        members = slice(None) if subset is None else self.subset == subset
        return getattr(self, readout)[row, members]

    def functions(self, subset: str) -> np.ndarray:
        """The eids of the named subset, in the answers' order."""
        if subset not in self.subset:
            raise ValueError(f"unknown subset {subset!r}")
        return self.eids[self.subset == subset]

    def differences_from_saved(self) -> tuple[float, float, float]:
        """Largest absolute differences from the saved readouts: P(yes), next-token P(yes), yes+no mass."""
        return (float(np.max(np.abs(self.p_yes - self.saved_p_yes))),
                float(np.max(np.abs(self.next_token_p_yes - self.saved_next_token_p_yes))),
                float(np.max(np.abs(self.yes_no_mass - self.saved_yes_no_mass))))


def _cells(record, direction, subsets, field):
    """(subset, alpha) -> the recorded field, with one value for every alpha in each subset."""
    try:
        series = record["by_direction"][direction]["by_subset"]
        if set(series) != set(subsets):
            raise ValueError("subset names differ")
        cells = {(subset, alpha): value for subset in subsets
                 for alpha, value in zip(record["alpha_grid"], series[subset][field], strict=True)}
        if field == "p_yes" and not all(np.isfinite(v) for v in cells.values()):
            raise ValueError("non-finite mean")
        return cells
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{direction}: expected {field} for every subset and alpha") from error


@dataclass(frozen=True)
class SteeringRun:
    """One model's steering run as the GPU job saved it: its record (settings, the fitted directions,
    their sigma, the subset means it computed), the checks it made, and its answers per direction."""
    model: Model
    record: dict
    checks: dict
    answers: dict[str, SteeredAnswers]

    @classmethod
    def load(cls, model: Model, directions: tuple[str, ...], subsets: tuple[str, ...]) -> SteeringRun:
        """Read a finished steering run whose runtime checks passed and whose files agree on every cell."""
        marker = paths.steering_done(model)
        try:
            done = json.loads(input_file(marker).read_text())
        except FileNotFoundError as error:
            raise ValueError(f"{model.key}: missing DONE.json") from error
        if (not isinstance(done, dict) or done.get("complete") is not True
                or done.get("gates_blocking_ok") is not True):
            raise ValueError(f"{model.key}: DONE.json must mark this model complete with passing gates")
        record = json.loads(input_file(paths.steering_record(model)).read_text())
        checks = json.loads(input_file(paths.steering_checks(model)).read_text())
        if record.get("model") != model.hf_id:
            raise ValueError(f"{model.key}: steer.json model {record.get('model')!r} != {model.hf_id!r}")
        by_direction, subset_eids = record.get("by_direction"), record.get("subset_eids")
        if (not isinstance(by_direction, dict) or tuple(by_direction) != directions
                or not isinstance(subset_eids, dict) or tuple(subset_eids) != subsets):
            raise ValueError(f"{model.key}: direction or subset order differs from the record")
        for name in ("index", "answers_yes_no", "selfcheck", "next_layer_input"):
            if not isinstance(checks.get(name), dict) or checks[name].get("ok") is not True:
                raise ValueError(f"{model.key}: the run did not pass {name}")
        if not isinstance(checks.get("alpha0_determinism"), dict):
            raise ValueError(f"{model.key}: the run did not record alpha0_determinism")

        answers = {}
        for direction in directions:
            flags = _cells(record, direction, subsets, "degraded")
            if any(flag is not False for flag in flags.values()):
                raise ValueError(f"{model.key}: a steered cell degraded below the yes+no mass threshold")
            _cells(record, direction, subsets, "p_yes")  # require one finite mean per cell
            a = SteeredAnswers.load(model, direction, subsets)
            if (list(a.alphas) != record.get("alpha_grid") or list(a.yes_ids) != record.get("yes_ids")
                    or list(a.no_ids) != record.get("no_ids")
                    or any(a.functions(s).tolist() != subset_eids[s] for s in subsets)):
                raise ValueError(f"{model.key}/{direction}: functions, alphas or answer ids differ")
            answers[direction] = a
        return cls(model, record, checks, answers)

    def recorded_means(self, direction: str) -> dict[tuple[str, float], float]:
        """(subset, alpha) -> the mean P(yes) the GPU run recorded for that cell."""
        return _cells(self.record, direction, self.record["subset_eids"], "p_yes")

    def recorded_degraded(self, direction: str) -> dict[tuple[str, float], bool]:
        """(subset, alpha) -> whether the GPU run marked that cell degraded."""
        return _cells(self.record, direction, self.record["subset_eids"], "degraded")
