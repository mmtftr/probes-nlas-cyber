"""Saved scores: read in one place, and aligned to the tokens or functions they score only after checking."""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from zipfile import BadZipFile

import numpy as np

from infra.data import Manifest
from infra.inputs import input_file
from infra.tokens import TokenTable


def _token_scores(saved, key, path):
    try:
        scores = saved[key]
    except ValueError as error:  # numpy refuses an object array before returning it
        raise ValueError(f"{path.name}: {error}") from error
    if not isinstance(scores, np.ndarray):
        raise ValueError(f"{path.name}: {key} is not an array")
    if scores.dtype.kind != "f":
        raise ValueError(f"{path.name}: expected floating-point scores, got {scores.dtype}")
    return scores


@dataclass(frozen=True)
class SplitScores:
    """Every live-code token scored by one head on one split, in export order."""

    eid: np.ndarray
    token_index: np.ndarray  # position in the original tokenization, before non-code tokens were removed
    start: np.ndarray
    end: np.ndarray
    labels: np.ndarray
    scores: np.ndarray  # as stored, float32

    @classmethod
    def load(cls, path: Path) -> SplitScores:
        """Read the checked columns of one split export."""
        with np.load(input_file(path)) as saved:
            eid, index = saved["eid"], saved["token_index"]
            offsets, labels, scores = saved["offsets"], saved["y"], _token_scores(saved, "scores", path)
        if any(a.dtype.kind != "i" or not a.dtype.isnative for a in (eid, index, offsets)):
            raise ValueError(f"{path.name}: eid, token_index and offsets must be native signed integers")
        if labels.dtype != bool or scores.dtype != np.float32:
            raise ValueError(f"{path.name}: expected bool labels and native float32 scores")
        if eid.ndim != 1 or any(a.shape != eid.shape for a in (index, labels, scores)):
            raise ValueError(f"{path.name}: eid, token_index, y and scores must be equal-length vectors")
        if offsets.shape != (len(eid), 2):
            raise ValueError(f"{path.name}: expected two character offsets per token")
        if not np.isfinite(scores).all():
            raise ValueError(f"{path.name}: a score is not finite")
        export = cls(eid, index, offsets[:, 0], offsets[:, 1], labels, scores)
        for function, tokens in export.by_function():
            if np.any(tokens.token_index[1:] <= tokens.token_index[:-1]):
                raise ValueError(f"{path.name}: token indices do not rise strictly in function {function}")
        return export

    def by_function(self):
        """Yield each eid in sorted order and its tokens in their original order."""
        order = np.argsort(self.eid, kind="stable")
        eids, first = np.unique(self.eid[order], return_index=True)
        for eid, at in zip(eids.tolist(), np.split(order, first[1:])):
            yield eid, SplitScores(self.eid[at], self.token_index[at], self.start[at], self.end[at],
                                   self.labels[at], self.scores[at])

    def checked_against(self, tokens: TokenTable, functions: Manifest) -> SplitScores:
        """Check split coverage and the token table's order, character extents and labels."""
        if set(np.unique(self.eid)) != functions.eids:
            raise ValueError("the split scores do not cover exactly the requested functions")
        for name in ("eid", "start", "end", "labels"):
            if not np.array_equal(getattr(self, name), getattr(tokens, name)):
                raise ValueError(f"split scores disagree with the token table on {name}")
        return self


@dataclass(frozen=True)
class LabelledTokenScores:
    """A transfer cell's token scores saved with their labels and pair ids, one entry per token."""

    path: Path

    def _read(self):
        path = input_file(self.path)
        try:
            saved = np.load(path)
            if isinstance(saved, np.ndarray):
                raise ValueError("expected an npz archive")
            with saved:
                if sorted(saved.files) != ["pair", "score", "y"]:
                    raise ValueError("expected exactly the arrays y, score and pair")
                return saved["y"], _token_scores(saved, "score", path), saved["pair"]
        except (ValueError, EOFError, BadZipFile) as error:
            raise ValueError(f"{path.name}: {error}") from error

    def aligned_to(self, tokens: TokenTable) -> np.ndarray:
        """Return one float64 score per token after checking the three vectors against the token table."""
        labels, scores, pairs = self._read()
        for vector, name, kind in ((labels, "y", "b"), (pairs, "pair", "U")):
            if not isinstance(vector, np.ndarray):
                raise ValueError(f"{self.path.name}: {name} is not an array")
            if vector.shape != (len(tokens),) or vector.dtype.kind != kind:
                raise ValueError(f"{self.path.name}: {name} has shape {vector.shape}, dtype {vector.dtype}")
        if not np.array_equal(labels, tokens.labels) or not np.array_equal(pairs, tokens.pair_ids):
            raise ValueError(f"{self.path.name}: labels or pair ids differ from the token table")
        if scores.shape != (len(tokens),):
            raise ValueError(f"{self.path.name}: score has shape {scores.shape}")
        scores = scores.astype(float, copy=False)
        if not np.isfinite(scores).all():
            raise ValueError(f"{self.path.name}: non-finite token scores")
        return scores


@dataclass(frozen=True)
class TokenScores:
    """The saved test scores of one token head: an npz with one vector per function, named by its eid,
    in the function's token order."""

    path: Path

    def aligned_to(self, tokens: TokenTable, functions: Manifest) -> np.ndarray:
        """One float64 score per entry of `tokens`, after checking the file scores exactly `functions`,
        each function's vector has one score per token, and every score is finite."""
        scores = np.empty(len(tokens))
        for eid, vector in self._checked_vectors(tokens, functions):
            scores[tokens.eid == eid] = vector
        if not np.isfinite(scores).all():
            raise ValueError(f"{self.path.name}: {np.sum(~np.isfinite(scores))} scores are not finite")
        return scores

    def max_per_function(self, tokens: TokenTable, functions: Manifest) -> np.ndarray:
        """The highest token score of each function, in the order of `functions` and in the stored precision
        (float32), after the checks of `_vectors`."""
        return np.array([vector.max() for vector in self._vectors(tokens, functions)])

    def last_per_function(self, tokens: TokenTable, functions: Manifest) -> np.ndarray:
        """The score of each function's last token, in the order of `functions` and in the stored precision
        (float32), after the checks of `_vectors`."""
        return np.array([vector[-1] for vector in self._vectors(tokens, functions)])

    def _vectors(self, tokens: TokenTable, functions: Manifest) -> list[np.ndarray]:
        """The score vector of each function, in the order of `functions`, after checking the file scores
        exactly `functions`, each vector has one score per token, every score is finite, and all use one
        floating-point type."""
        by_eid = dict(self._checked_vectors(tokens, functions))
        vectors = [by_eid[row["eid"]] for row in functions]
        unusable = sum(len(vector) == 0 or not np.isfinite(vector).all() for vector in vectors)
        stored_as = {vector.dtype for vector in vectors}
        if unusable or len(stored_as) != 1:
            raise ValueError(f"{self.path.name}: {unusable} functions have no score or a score that is not "
                             f"finite; stored as {sorted(map(str, stored_as))}, expected one floating-point type")
        return vectors

    def _checked_vectors(self, tokens: TokenTable, functions: Manifest):
        """Yield each function's eid and saved score vector, after checking the file scores exactly `functions`
        and each vector has one score per token of that function in `tokens`."""
        counts = dict(zip(*np.unique(tokens.eid, return_counts=True)))
        with np.load(input_file(self.path)) as saved:
            self._scores_exactly(saved, functions)
            for eid in counts.keys() | functions.eids:
                count = counts.get(eid)
                vector = _token_scores(saved, str(eid), self.path) if str(eid) in saved.files else None
                if vector is None or vector.shape != (count,):  # a second column would be pooled too
                    found = "no scores" if vector is None else f"scores of shape {vector.shape}"
                    raise ValueError(f"{self.path.name}: function {eid} has {count or 'no'} tokens but {found}")
                yield eid, vector

    def _scores_exactly(self, saved, functions: Manifest) -> None:
        """Raise unless the opened file `saved` scores exactly `functions`."""
        scored, asked = set(saved.files), {str(eid) for eid in functions.eids}  # a vector is named by its eid
        if scored != asked:
            raise ValueError(f"{self.path.name}: scores {len(scored)} functions, but {len(functions)} are "
                             f"asked for ({len(scored - asked)} not among them, "
                             f"{len(asked - scored)} missing)")


@dataclass(frozen=True)
class FunctionScores:
    """One saved score per function: the functions' eids, their scores in the stored dtype, and the labels
    and languages (as the manifest spells them) if they were saved with them."""

    name: str  # where the scores come from, for messages
    eids: np.ndarray
    scores: np.ndarray
    labels: np.ndarray | None = None
    languages: np.ndarray | None = None

    def __post_init__(self):
        saved = {"eids": self.eids, "scores": self.scores, "labels": self.labels, "languages": self.languages}
        lengths = {name: len(values) for name, values in saved.items() if values is not None}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"{self.name}: " + ", ".join(f"{n} {name}" for name, n in lengths.items()))
        if np.asarray(self.eids).dtype.kind not in "iu":  # 5.5 must not be read as function 5
            raise ValueError(f"{self.name}: the eids are {np.asarray(self.eids).dtype}, not integers")
        if self.scores.dtype.kind != "f":
            raise ValueError(f"{self.name}: expected floating-point scores, got {self.scores.dtype}")

    def only(self, functions: Manifest) -> FunctionScores:
        """The scores of `functions`, in their order. Each must be scored exactly once, and saved labels and
        languages must be the manifest's."""
        eids = [int(eid) for eid in self.eids]
        times = Counter(eids)
        unscored = [row["eid"] for row in functions if times[row["eid"]] != 1]
        if unscored:
            raise ValueError(f"{self.name}: {len(unscored)} of {len(functions)} functions are not scored "
                             f"exactly once (eids {unscored[:5]}...)")
        position = {eid: index for index, eid in enumerate(eids)}
        at = np.array([position[row["eid"]] for row in functions], int)
        labels = None if self.labels is None else self.labels[at]
        if labels is not None and not np.array_equal(labels, functions.labels):
            raise ValueError(f"{self.name}: {np.sum(labels != functions.labels)} saved labels differ from "
                             "the manifest's")
        languages = None if self.languages is None else self.languages[at]
        if languages is not None and languages.tolist() != [row["lang"] for row in functions]:
            raise ValueError(f"{self.name}: saved languages differ from the manifest's")
        return FunctionScores(self.name, self.eids[at], self.scores[at], labels, languages)

    def aligned_to(self, functions: Manifest) -> np.ndarray:
        """The scores in the order of `functions`, dtype unchanged, after checking that exactly these
        functions are scored (none missing, none extra, none twice) and saved labels and languages are the
        manifest's."""
        if sorted(int(eid) for eid in self.eids) != sorted(row["eid"] for row in functions):
            raise ValueError(f"{self.name}: scores {len(self.eids)} functions, not exactly the "
                             f"{len(functions)} asked for")
        return self.only(functions).scores
