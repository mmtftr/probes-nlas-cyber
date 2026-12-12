"""Trained heads: one token probe of one kind on one model's hidden states, trained on one dataset.
Also loads matched-layer transfer scores and per-CWE probe scores."""
from __future__ import annotations

import json
from dataclasses import dataclass

from infra import paths
from infra.inputs import input_file
from infra.models import Model
from infra.scores import LabelledTokenScores, SplitScores, TokenScores


@dataclass(frozen=True)
class Head:
    """One trained token probe, with its training record and its saved test scores."""

    dataset: str
    model: Model
    kind: str  # "linear" or "mlp"

    @property
    def key(self) -> str:
        """How the head is named in gate keys, e.g. "sven/gemma-3-1b-it/linear"."""
        return f"{self.dataset}/{self.model.key}/{self.kind}"

    def training_record(self) -> dict:
        """What training recorded for this head (its part of training.json)."""
        return json.loads(input_file(paths.head_record(self.dataset, self.model)).read_text())[self.kind]

    def test_scores(self) -> TokenScores:
        """The scores the head gave every token of the test functions."""
        return TokenScores(paths.head_scores(self.dataset, self.model, self.kind))

    def split_scores(self, split: str) -> SplitScores:
        """The export of all live-code tokens of the split, scored by this head."""
        return SplitScores.load(paths.split_scores(self.dataset, self.model, self.kind, split))


def transfer_scores(model: Model, layer: int, source: str, target: str) -> LabelledTokenScores:
    """The test scores of a probe trained and applied at the same layer."""
    return LabelledTokenScores(paths.transfer_cell_scores(model, layer, source, target))


def matched_transfer_grid(model: Model, layer: int) -> list[dict]:
    """The recorded cell AUCs of a matched-layer transfer grid at one layer."""
    return json.loads(input_file(paths.matched_transfer_grid(model, layer)).read_text())


def per_cwe_grid(model: Model, dataset: str = "primevul") -> list[dict]:
    """The recorded cell AUCs of a model's single-CWE transfer grid."""
    saved = json.loads(input_file(paths.per_cwe_grid(model, dataset)).read_text())
    return saved["cells"] if isinstance(saved, dict) else saved


def disagreeing_aucs(points, recorded, tolerance):
    """Cell keys missing from either grid, undefined, or outside the run's absolute tolerance."""
    return [key for key in sorted(points.keys() | recorded.keys())
            if points.get(key) is None or recorded.get(key) is None
            or not abs(points[key] - recorded[key]) < tolerance]


def primevul_per_cwe_scores(model: Model, cwe: int, dataset: str = "primevul") -> TokenScores:
    """The saved test scores of a probe trained on one CWE of PrimeVul."""
    return TokenScores(paths.per_cwe_probe_scores(model, cwe, dataset))
