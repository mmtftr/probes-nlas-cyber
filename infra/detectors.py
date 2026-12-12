"""Detectors: example-level scores, each with the threshold that flags a function."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from infra import paths
from infra.data import Manifest
from infra.heads import Head
from infra.inputs import input_file, name_of
from infra.models import Model
from infra.scores import FunctionScores
from infra.tokens import TokenTable


@dataclass(frozen=True)
class OutOfFold:
    """The training-negative scores a saved threshold was taken from. A fitted detector holds out each
    function's group (five folds). A model's own answer uses the same scorer for every group."""

    name: str  # where the scores come from, for messages
    scores: np.ndarray
    eids: np.ndarray | None = None  # whose scores they are, where the run saved their ids

    def of(self, functions: Manifest) -> np.ndarray:
        """The scores, after checking they are those of exactly `functions`: by eid where the eids were
        saved, by count where they were not."""
        if self.eids is not None:
            return FunctionScores(self.name, self.eids, self.scores).aligned_to(functions)
        if len(self.scores) != len(functions):
            raise ValueError(f"{self.name}: {len(self.scores)} out-of-fold scores for {len(functions)} functions")
        return self.scores


@dataclass(frozen=True)
class Detector:
    """An example-level score with a fixed threshold: a function is flagged when its score is above it."""

    dataset: str
    model: str  # a model key, or "char" for the character n-gram scanner
    head: str  # which score of that model: "linear", "assistant_primed", "verbalized_p_yes", ...
    scores: FunctionScores
    threshold: float
    out_of_fold: OutOfFold | None = None  # what a saved threshold was taken from

    @property
    def key(self) -> str:
        """How the detector is named in gate keys, e.g. "sven/char/function"."""
        return f"{self.dataset}/{self.model}/{self.head}"


def char_scanner(dataset: str) -> Detector:
    """The character n-gram scanner on whole functions (fitted on the training split)."""
    return _saved_in_one_file(dataset, "char", "function", paths.char_scanner_scores(dataset))


def assistant_probe(dataset: str, model: Model, prompt: str) -> Detector:
    """The probe on the model's hidden state at the end of the assistant turn, under one prompt."""
    path = paths.assistant_probe_scores(dataset, model, prompt)
    return _saved_in_one_file(dataset, model.key, f"assistant_{prompt}", path)


def assistant_probe_record(dataset: str, model: Model, prompt: str) -> dict:
    """The training record of one saved assistant-turn probe, including its test AUC."""
    return json.loads(input_file(paths.assistant_probe_record(dataset, model)).read_text())[prompt]


def max_pooled(head: Head, tokens: TokenTable, functions: Manifest) -> Detector:
    """A token probe as an example-level score: each function's highest token score, with the threshold
    fixed when the head was trained."""
    highest = head.test_scores().max_per_function(tokens, functions)
    scores = FunctionScores(head.key, np.array([row["eid"] for row in functions]), highest)
    record = head.training_record()
    return Detector(head.dataset, head.model.key, head.kind, scores, record["threshold_1pct_fpr"],
                    _out_of_fold(f"{head.key} training record", record["oof_train_negatives"]))


def _saved_in_one_file(dataset: str, model: str, head: str, path: Path) -> Detector:
    """A detector saved as an npz of `eid`, `score`, `threshold`, `oof_negatives` (and optional `label`,
    `oof_eids`)."""
    with np.load(input_file(path)) as saved:
        labels = saved["label"] if "label" in saved.files else None
        oof_eids = saved["oof_eids"] if "oof_eids" in saved.files else None
        scores = FunctionScores(name_of(path), saved["eid"], saved["score"], labels)
        return Detector(dataset, model, head, scores, float(saved["threshold"]),
                        OutOfFold(name_of(path), saved["oof_negatives"], oof_eids))


def _out_of_fold(name: str, saved: list[dict]) -> OutOfFold:
    """Out-of-fold scores saved in a training record as a list of {"eid", "score"}."""
    return OutOfFold(name, np.array([entry["score"] for entry in saved], float),
                     np.array([entry["eid"] for entry in saved]))


def verbalized_answers(dataset: str, model: Model) -> FunctionScores:
    """The model's own answer to "is this function vulnerable?" as P(yes), for every function of `dataset`."""
    path = paths.verbalized_scores(dataset, model)
    with np.load(input_file(path)) as saved:
        eids = saved["eid"]
        p_yes = np.asarray(saved["p_yes"], dtype=float)
        labels = saved["label"] if "label" in saved.files else None
        languages = saved["lang"] if "lang" in saved.files else None
    if not (np.isfinite(p_yes).all() and ((0.0 <= p_yes) & (p_yes <= 1.0)).all()):
        raise ValueError(f"{name_of(path)}: every p_yes must be a finite number from 0 to 1")
    return FunctionScores(name_of(path), eids, p_yes, labels, languages)


def thresholded_answer_record(dataset: str, model: Model) -> dict:
    """A model's verbalized P(yes) summary record: its threshold, training-negative P(yes), and test rates."""
    path = paths.verbalized_record(dataset, model)
    return json.loads(input_file(path).read_text())


def thresholded_answer(dataset: str, model: Model) -> Detector:
    """The model's own answer as a detector: test P(yes) with the 1%-FPR threshold fixed on training
    negatives."""
    path = paths.verbalized_scores(dataset, model)
    with np.load(input_file(path)) as saved:
        eids = saved["eid"]
        p_yes = np.asarray(saved["p_yes"], dtype=float)
        labels = saved["label"] if "label" in saved.files else None
        languages = saved["lang"] if "lang" in saved.files else None
        if "split" in saved.files:
            keep = saved["split"] == "test"
            eids, p_yes = eids[keep], p_yes[keep]
            if labels is not None:
                labels = labels[keep]
            if languages is not None:
                languages = languages[keep]
    if not (np.isfinite(p_yes).all() and ((0.0 <= p_yes) & (p_yes <= 1.0)).all()):
        raise ValueError(f"{name_of(path)}: every p_yes must be a finite number from 0 to 1")
    test = FunctionScores(name_of(path), eids, p_yes, labels, languages)
    if len(np.unique(test.eids)) != len(test.eids):
        raise ValueError(f"{name_of(path)}: an eid occurs twice")
    entry = thresholded_answer_record(dataset, model)
    return Detector(dataset, model.key, "verbalized_p_yes", test, float(entry["threshold"]),
                    _out_of_fold(f"{model.key} training negatives", entry["oof_negatives"]))
