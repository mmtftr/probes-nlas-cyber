"""The language models the probes read: the only place a model name is written."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Model:
    """One language model and the dataset artifacts evaluated for it."""

    key: str  # the Hugging Face repo name in lower case
    hf_id: str
    tokenizer_family: str | None  # None: steering-only model (no token table built)
    label: str  # how the figures name the model
    saved: frozenset[str]  # "<dataset> <artifact>" for each artifact in ARTIFACTS evaluated on this model

    @property
    def slug(self) -> str:
        """The Hugging Face id formatted as a directory name, e.g. "google_gemma-3-1b-it"."""
        return self.hf_id.replace("/", "_")


class Registry:
    """The models in registry order (by family, then size), found by key."""

    def __init__(self, *models: Model):
        self._by_key = {model.key: model for model in models}

    def __iter__(self):
        return iter(self._by_key.values())

    def __getitem__(self, key: str) -> Model:
        return self._by_key[key]

    def with_token_probe(self, dataset: str) -> list[Model]:
        """The models that have token heads trained on `dataset`."""
        return self._saving(dataset, "token heads")

    def with_assistant_probe(self, dataset: str) -> list[Model]:
        """The models that have probes on the assistant turn trained on `dataset`."""
        return self._saving(dataset, "assistant probes")

    def with_verbalized_answer(self, dataset: str) -> list[Model]:
        """The models whose own answer (P(yes)) was saved for every function of `dataset`."""
        return self._saving(dataset, "verbalized answers")

    def with_thresholded_answer(self, dataset: str) -> list[Model]:
        """The models with P(yes) saved for the test functions of `dataset` and a threshold fixed on its
        training negatives."""
        return self._saving(dataset, "thresholded answers")

    def _saving(self, dataset: str, artifact: str) -> list[Model]:
        return [model for model in self if f"{dataset} {artifact}" in model.saved]


CHAT = ("token heads", "assistant probes", "verbalized answers")  # an instruction-tuned model on SVEN
ARTIFACTS = (*CHAT, "thresholded answers", "steering run")


def _saved(sven: tuple[str, ...] = (), primevul: tuple[str, ...] = ()) -> frozenset[str]:
    """Declare which artifacts are evaluated for a model on each dataset."""
    unknown = set(sven + primevul) - set(ARTIFACTS)
    if unknown:
        raise ValueError(f"no artifact {sorted(unknown)}: the artifacts are {ARTIFACTS}")
    return frozenset([f"sven {artifact}" for artifact in sven]
                     + [f"primevul {artifact}" for artifact in primevul])


MODELS = Registry(
    Model("gemma-3-1b-it", "google/gemma-3-1b-it", "gemma", "gemma 1B", _saved(sven=CHAT)),
    Model("gemma-3-4b-it", "google/gemma-3-4b-it", "gemma", "gemma 4B", _saved(sven=CHAT)),
    Model("gemma-3-12b-pt", "google/gemma-3-12b-pt", "gemma", "gemma 12B-pt", _saved(sven=("token heads",))),
    Model("gemma-3-12b-it", "google/gemma-3-12b-it", "gemma", "gemma 12B",
          _saved(sven=CHAT, primevul=("token heads", "assistant probes", "thresholded answers"))),
    Model("gemma-3-27b-it", "google/gemma-3-27b-it", "gemma", "gemma 27B",
          _saved(sven=(*CHAT, "steering run"), primevul=("assistant probes", "thresholded answers"))),
    Model("qwen2.5-coder-7b-instruct", "Qwen/Qwen2.5-Coder-7B-Instruct", "qwen", "qwen 7B",
          _saved(sven=CHAT, primevul=("token heads", "assistant probes", "thresholded answers"))),
    Model("qwen2.5-coder-32b-instruct", "Qwen/Qwen2.5-Coder-32B-Instruct", "qwen", "qwen 32B",
          _saved(sven=(*CHAT, "steering run"), primevul=("assistant probes", "thresholded answers"))),
    Model("qwen3-32b", "Qwen/Qwen3-32B", None, "qwen3 32B", _saved(sven=("steering run",))),
    Model("qwen3.6-27b", "Qwen/Qwen3.6-27B", None, "qwen3.6 27B", _saved(sven=("steering run",))),
)
