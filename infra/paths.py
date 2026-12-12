"""Every path the code uses: the repo, the store of generated artifacts, and the uniform store/ layout."""
from __future__ import annotations

import os
from pathlib import Path

from infra.models import Model

REPO = Path(__file__).resolve().parent.parent
STORE = Path(os.environ.get("PROBES_STORE", REPO / "store"))


def experiment(name: str) -> Path:
    """The folder of one experiment."""
    return REPO / "experiments" / name


def experiments() -> list[str]:
    """Every experiment folder that defines an experiment.py, sorted by name."""
    return sorted(file.parent.name for file in (REPO / "experiments").glob("*/experiment.py") if file.is_file())


def figures(experiment: str) -> Path:
    """The folder a figure.py writes its images to."""
    return REPO / "experiments" / experiment / "figures"


def experiments_with_figures() -> list[str]:
    """The experiments that have a figure.py, sorted by name."""
    return sorted(file.parent.name for file in (REPO / "experiments").glob("*/figure.py") if file.is_file())


def sven_split_meta() -> Path:
    """The committed hashed SVEN split assignment metadata."""
    return REPO / "data" / "sven_split_meta.hashed.json"


# ---- Datasets, manifests and live-code token tables ----


def raw_dataset(dataset: str) -> Path:
    """The downloaded raw before/after pairs of a dataset."""
    return STORE / "raw" / f"{dataset}.jsonl"


def manifest(dataset: str) -> Path:
    """The built manifest of a dataset: one JSON row per function."""
    return STORE / "manifests" / f"{dataset}.jsonl"


def token_table(dataset: str, family: str | None) -> Path:
    """The live-code tokens of a dataset under one tokenizer family, with their labels."""
    if family is None:
        raise LookupError("no token table exists for a model without a tokenizer_family")
    return STORE / "tokens" / f"{dataset}-{family}.npz"


def tokenizer(family: str) -> Path:
    """The cached tokenizer.json of one model family ("qwen" or "gemma")."""
    return STORE / "tokens" / f"{family}-tokenizer.json"


# ---- Token activations and token probes ----


def activations_dir(dataset: str, model: Model) -> Path:
    """The resumable layer-shard activation store of one model on one dataset."""
    return STORE / "activations" / dataset / model.slug


def head_dir(dataset: str, model: Model) -> Path:
    """The folder holding a model's trained token probes and scores on a dataset."""
    return STORE / "heads" / dataset / model.slug


def head_checkpoint(dataset: str, model: Model, kind: str) -> Path:
    """The saved PyTorch weights of one token head ("linear" or "mlp")."""
    return head_dir(dataset, model) / f"{kind}.pt"


def head_scores(dataset: str, model: Model, kind: str) -> Path:
    """The saved test token scores of one token head (one vector per eid)."""
    return head_dir(dataset, model) / f"{kind}-scores.npz"


def head_record(dataset: str, model: Model) -> Path:
    """The training record of a model's token heads on a dataset."""
    return head_dir(dataset, model) / "training.json"


def head_selection(dataset: str, model: Model) -> Path:
    """The validation layer/hyperparameter sweep record for a model's token heads."""
    return head_dir(dataset, model) / "selection.json"


def split_scores(dataset: str, model: Model, kind: str, split: str) -> Path:
    """The per-token score export of one token head on one split ("train", "validation", "test")."""
    return head_dir(dataset, model) / f"{kind}-{split}.npz"


# ---- Verbalized P(yes) answers ----


def verbalized_scores(dataset: str, model: Model) -> Path:
    """The model's verbalized P(yes) arrays for every eligible function of a dataset."""
    return STORE / "verbalized" / dataset / f"{model.slug}.npz"


def verbalized_record(dataset: str, model: Model) -> Path:
    """The model's verbalized P(yes) summary record, threshold, and training-negative scores."""
    return STORE / "verbalized" / dataset / f"{model.slug}.json"


# ---- Assistant-turn hidden states and probes ----


def hidden_states(dataset: str, model: Model, prompt: str) -> Path:
    """The assistant-turn hidden states of every function under one prompt ("primed" or "neutral")."""
    return STORE / "assistant" / dataset / f"{model.slug}-{prompt}-hidden.npz"


def assistant_probe_scores(dataset: str, model: Model, prompt: str) -> Path:
    """The fitted assistant-turn probe, test scores, threshold, and out-of-fold scores under one prompt."""
    return STORE / "assistant" / dataset / f"{model.slug}-{prompt}-probe.npz"


def assistant_probe_record(dataset: str, model: Model) -> Path:
    """The training summary record of a model's assistant-turn probes on a dataset."""
    return STORE / "assistant" / dataset / f"{model.slug}-results.json"


# ---- Text-only baseline scanners ----


def text_scanner_scores(dataset: str, tokenizer: str) -> Path:
    """The test-token scores of the token text scanners of a dataset under one tokenizer family."""
    return STORE / "scanners" / f"{dataset}-{tokenizer}-token.npz"


def char_scanner_scores(dataset: str) -> Path:
    """The character n-gram scanner's test scores, threshold, and out-of-fold training-negative scores."""
    return STORE / "scanners" / f"{dataset}-function-char.npz"


# ---- Per-CWE probes and cross-dataset transfer ----


def per_cwe_dir(dataset: str, model: Model) -> Path:
    """The folder holding single-CWE linear token probe outputs for one model on a dataset."""
    return STORE / "percwe" / dataset / model.slug


def per_cwe_probe_scores(model: Model, cwe: int, dataset: str = "primevul") -> Path:
    """The test token scores of the probe trained on one CWE."""
    return per_cwe_dir(dataset, model) / f"CWE-{cwe}-scores.npz"


def per_cwe_grid(model: Model, dataset: str = "primevul") -> Path:
    """The recorded per-CWE transfer grid for one model."""
    return per_cwe_dir(dataset, model) / "grid.json"


def transfer_dir(model: Model) -> Path:
    """The folder holding matched-layer cross-dataset transfer outputs for one model."""
    return STORE / "transfer" / model.slug


def transfer_cell_scores(model: Model, layer: int, source: str, target: str) -> Path:
    """The labelled test token scores of a matched-layer transfer cell."""
    return transfer_dir(model) / f"L{layer}-{source}-to-{target}.npz"


def matched_transfer_grid(model: Model, layer: int) -> Path:
    """The matched-layer transfer run's recorded AUCs at one layer."""
    return transfer_dir(model) / f"L{layer}-grid.json"


# ---- Activation steering ----


def steering_dir(model: Model) -> Path:
    """The folder holding one model's activation steering outputs."""
    return STORE / "steering" / model.slug


def steering_record(model: Model) -> Path:
    """One model's steering settings, fitted directions, sigma, and subset means."""
    return steering_dir(model) / "steer.json"


def steering_checks(model: Model) -> Path:
    """The runtime sanity checks recorded during one model's steering run."""
    return steering_dir(model) / "gates.json"


def steering_done(model: Model) -> Path:
    """The completion marker written after one model's steering run finishes."""
    return steering_dir(model) / "DONE.json"


def steered_answers(model: Model, direction: str) -> Path:
    """The model's steered P(yes) and log-probabilities under one direction, per alpha and function."""
    return steering_dir(model) / f"pf_{direction}.npz"
