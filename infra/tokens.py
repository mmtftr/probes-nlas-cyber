"""A model family's tokenizer and the table of live-code tokens saved under it."""
from __future__ import annotations

from dataclasses import dataclass, fields

import numpy as np
from tokenizers import Tokenizer as _Saved

from infra import paths
from infra.data import Manifest
from infra.inputs import input_file


@dataclass(frozen=True)
class Tokenizer:
    """A model family's tokenizer, read from its saved tokenizer.json. Here it only splits code into
    tokens; no model runs."""

    saved: _Saved

    @classmethod
    def load(cls, family: str) -> Tokenizer:
        """Read the pinned tokenizer of the family."""
        return cls(_Saved.from_file(str(input_file(paths.tokenizer(family)))))

    def spans(self, codes: list[str]) -> list[np.ndarray]:
        """For each text, the character offsets [start, end) of every token, one row per token. Special
        tokens are included: Gemma's start-of-text token has the empty span (0, 0)."""
        return [np.asarray(text.offsets, int).reshape(-1, 2) for text in self.saved.encode_batch(codes)]


# The saved columns and the kind of numpy type each must have: signed integers, bool, text. A 0/1 integer
# used as a mask would pick tokens 0 and 1; an unsigned offset minus 48 would wrap around.
_SAVED = {"eid": "i", "a": "i", "b": "i", "y": "b", "split": "U", "pair": "U", "lang": "U", "train": "b"}


@dataclass(frozen=True)
class TokenTable:
    """Equal-length arrays, one entry per token, in the saved order (by function, then position)."""

    eid: np.ndarray  # the function the token belongs to
    start: np.ndarray  # character offsets of the token in the function's code
    end: np.ndarray
    labels: np.ndarray  # bool: the token overlaps a strict vulnerable span
    split: np.ndarray  # "train", "validation" or "test"
    pair_ids: np.ndarray  # the original pair-id strings, never recoded
    language: np.ndarray  # "C/C++" or "Python"
    trainable: np.ndarray  # bool: token probes train on it (a training function of a subtractive pair)

    @classmethod
    def load(cls, dataset: str, family: str) -> TokenTable:
        """The saved table of a dataset under the tokenizer of `family` ("gemma" or "qwen")."""
        path = paths.token_table(dataset, family)
        with np.load(input_file(path)) as saved:
            wrong = {name: str(saved[name].dtype) for name, kind in _SAVED.items()
                     if saved[name].dtype.kind != kind or not saved[name].dtype.isnative}
            if wrong:
                raise ValueError(f"{path.name}: columns stored as {wrong}; eid, a and b are signed integers, "
                                 "y and train are bool, and split, pair and lang are text, all in this "
                                 "machine's byte order")
            split = saved["split"]
            known = np.isin(split, ("train", "validation", "test"))
            if not known.all():
                raise ValueError(f"{path.name}: unknown token split {str(split[~known][0])!r}")
            return cls(eid=saved["eid"], start=saved["a"], end=saved["b"], labels=saved["y"],
                       split=split, pair_ids=saved["pair"], language=saved["lang"],
                       trainable=saved["train"])

    def train(self) -> TokenTable:
        """The tokens of training functions, order kept."""
        return self._split("train")

    def test(self) -> TokenTable:
        """The tokens of test functions, order kept."""
        return self._split("test")

    def validation(self) -> TokenTable:
        """The tokens of validation functions, order kept."""
        return self._split("validation")

    def _split(self, name: str) -> TokenTable:
        return self._select(self.split == name)

    def in_language(self, language: str) -> TokenTable:
        """The tokens of functions written in this language, in their saved order."""
        keep = self.language == language
        if not keep.any():
            raise ValueError(f"no token has language {language!r}")
        return self._select(keep)

    def _select(self, keep: np.ndarray) -> TokenTable:
        return TokenTable(**{f.name: getattr(self, f.name)[keep] for f in fields(self)})

    def spans_by_function(self) -> dict[int, np.ndarray]:
        """eid -> the character offsets [start, end) of the function's saved (live-code) tokens, one row
        per token, in token order."""
        order = np.argsort(self.eid, kind="stable")  # by function, the tokens of each in their saved order
        eids, starts = np.unique(self.eid[order], return_index=True)  # where each function's tokens begin
        spans = np.column_stack((self.start[order], self.end[order]))
        return dict(zip(eids.tolist(), np.split(spans, starts[1:])))

    def max_per_function(self, scores: np.ndarray, functions: Manifest) -> np.ndarray:
        """The highest of `scores` (one per token of this table) within each function of `functions`, in
        their order, as float64."""
        if np.shape(scores) != (len(self),):
            raise ValueError(f"{np.shape(scores)} scores for {len(self)} tokens, expected one per token")
        eids, index = np.unique(self.eid, return_inverse=True)
        highest = np.full(len(eids), -np.inf)
        np.maximum.at(highest, index, scores)  # highest[i] = the largest score among the tokens of eids[i]
        by_eid = dict(zip(eids.tolist(), highest))
        missing = functions.eids - by_eid.keys()
        if missing:
            raise ValueError(f"{len(missing)} requested functions have no tokens (first eid {min(missing)})")
        return np.array([by_eid[row["eid"]] for row in functions], dtype=float)

    def pooled_and_each_language(self):
        """Yield ("pooled", all-true mask), then (language, mask) for each language in sorted order."""
        yield "pooled", np.ones(len(self), bool)
        for language in sorted(set(self.language)):
            yield str(language), self.language == language

    def __len__(self) -> int:
        return len(self.eid)


def in_order_among(spans: np.ndarray, all_spans: np.ndarray) -> bool:
    """Whether every row of `spans` occurs among the rows of `all_spans`, in the same order (rows may lie
    between them): true when `spans` are some of a tokenizer's tokens `all_spans`, none moved or changed."""
    rows, position = all_spans.tolist(), 0
    for span in spans.tolist():
        while position < len(rows) and rows[position] != span:  # search on from the last span found
            position += 1
        if position == len(rows):
            return False  # the rows ran out before this span was found
        position += 1
    return True


def runs(flagged: np.ndarray, token_index: np.ndarray) -> list[np.ndarray]:
    """The maximal runs of flagged tokens with consecutive token indices, as positions in the table."""
    positions = np.flatnonzero(flagged)
    if not len(positions):
        return []
    return np.split(positions, np.flatnonzero(np.diff(token_index[positions]) != 1) + 1)


def overlapping(start: np.ndarray, end: np.ndarray, spans) -> np.ndarray:
    """Which tokens overlap one of the half-open character spans [lo, hi)."""
    hit = np.zeros(np.shape(start), bool)
    for lo, hi in spans:
        hit |= (start < hi) & (end > lo)
    return hit
