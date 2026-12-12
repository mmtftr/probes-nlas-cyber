"""The datasets: one manifest row per function, the subsets of rows the experiments use, and their pairs."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import KFold

from infra import paths
from infra.inputs import input_file

LANGUAGES = {"python": "Python", "c": "C/C++", "cpp": "C/C++"}  # a manifest's `lang` -> how the post names it


@dataclass(frozen=True)
class Manifest:
    """Rows of a dataset's manifest (one dict per function), in manifest order."""

    rows: list[dict]

    @classmethod
    def load(cls, dataset: str) -> Manifest:
        """All rows of the dataset's manifest, checked by `check_rows`."""
        text = input_file(paths.manifest(dataset)).read_text()
        return cls(check_rows(dataset, [json.loads(line) for line in text.splitlines()]))

    def eligible(self) -> Manifest:
        """The rows the analyses use."""
        return Manifest([row for row in self.rows if row["eligible"]])

    def train(self) -> Manifest:
        """The rows of the training split."""
        return Manifest([row for row in self.rows if row["split"] == "train"])

    def test(self) -> Manifest:
        """The rows of the test split."""
        return Manifest([row for row in self.rows if row["split"] == "test"])

    def where(self, **equal) -> Manifest:
        """The rows whose fields equal the given values, e.g. `where(label=0)`."""
        return Manifest([row for row in self.rows
                         if all(row[name] == value for name, value in equal.items())])

    def with_own_cwe(self, cwes: tuple[str, ...]) -> Manifest:
        """Rows whose own cwe is in `cwes` (e.g. "CWE-089"). A fixed SVEN function has no CWE of its own.
        `cwes_of_vulnerable_member` also gives a fix the CWEs of the function it fixes."""
        if any(isinstance(row["cwe"], list) for row in self):
            raise ValueError("with_own_cwe needs a scalar cwe per function")
        return Manifest([row for row in self if row["cwe"] in cwes])

    def first_by_eid(self, n: int) -> Manifest:
        """The n rows with the smallest eids, in eid order (all of them if there are fewer)."""
        return Manifest(sorted(self.rows, key=lambda row: row["eid"])[:n])

    @property
    def eids(self) -> set[int]:
        """The example ids of the rows."""
        return {row["eid"] for row in self.rows}

    @property
    def labels(self) -> np.ndarray:
        """1 for a vulnerable function, 0 for a fixed one, per row."""
        return np.array([row["label"] for row in self.rows], int)

    @property
    def pair_ids(self) -> np.ndarray:
        """The pair-id string of each row."""
        return np.array([row["pair_id"] for row in self.rows], str)

    @property
    def group_ids(self) -> list:
        """The group id of each row, as the manifest has it (out-of-fold scores hold whole groups out, never
        part of one)."""
        return [row["group_id"] for row in self.rows]

    def held_out_folds(self, folds: int, seed: int):
        """Split the sorted distinct groups into shuffled folds. Yield the held-out function mask per fold."""
        groups = self.group_ids
        distinct = sorted(set(groups))
        for _, held in KFold(folds, shuffle=True, random_state=seed).split(distinct):
            held_out = {distinct[index] for index in held}
            yield np.array([group in held_out for group in groups])

    @property
    def languages(self) -> np.ndarray:
        """"Python" or "C/C++", per row."""
        return np.array([LANGUAGES[row["lang"]] for row in self.rows], str)

    @property
    def code(self) -> dict[int, str]:
        """The source text of each row's function, by eid."""
        return {row["eid"]: row["code"] for row in self.rows}

    def _cwes_by_pair(self) -> dict:
        """Each pair's vulnerable function supplies its CWE list to both members."""
        vulnerable = [row for row in self.rows if row["label"] == 1]
        listed = {row["pair_id"]: row["cwe"] for row in vulnerable}  # a string or a list of strings
        if len(listed) != len(vulnerable) or listed.keys() != {row["pair_id"] for row in self.rows}:
            raise ValueError("every pair must have exactly one vulnerable row")
        return {pair: cwes if isinstance(cwes, list) else [cwes] for pair, cwes in listed.items()}

    def cwes_of_vulnerable_member(self) -> list[list[str]]:
        """Per row, the CWEs of the vulnerable member of the row's pair: a fix carries the CWEs of the
        function it fixes. Every pair must have exactly one vulnerable row among these rows."""
        by_pair = self._cwes_by_pair()
        return [[cwe for cwe in by_pair[row["pair_id"]] if cwe] for row in self.rows]

    def cwe_numbers_by_pair(self) -> dict[str, frozenset[int]]:
        """Pair id -> the CWE numbers of its vulnerable function (CWE-089 and CWE-89 are both 89)."""
        by_pair = {}
        for pair, cwes in self._cwes_by_pair().items():
            numbers = set()
            for cwe in cwes:
                if cwe is None:
                    continue
                if not isinstance(cwe, str) or not re.fullmatch(r"CWE-\d+", cwe):
                    raise ValueError(f"pair {pair}: expected CWE- followed by digits, got {cwe!r}")
                numbers.add(int(cwe[4:]))
            by_pair[pair] = frozenset(numbers)
        return by_pair

    def each_language(self):
        """Yield (language, mask of its rows) for each language of the rows, in sorted order."""
        languages = self.languages
        for language in sorted(set(languages)):
            yield str(language), languages == language

    def in_language(self, language: str) -> Manifest:
        """The functions written in the given language ("Python" or "C/C++"), in manifest order."""
        if language not in LANGUAGES.values():
            raise ValueError(f"unknown language {language!r}")
        return Manifest([row for row in self if LANGUAGES[row["lang"]] == language])

    def pooled_and_each_language_and_cwe(self, cwes: tuple[str, ...] | None = None):
        """Yield ("pooled", all-true mask), then (language, mask) for each language in sorted order, then
        (CWE, mask) for each CWE, a row in every CWE of its pair: the CWEs named in `cwes`, in that order
        (each must have a row), or by default every CWE of the rows in string order (CWE-119 before
        CWE-17)."""
        yield "pooled", np.ones(len(self), bool)
        yield from self.each_language()
        per_row = self.cwes_of_vulnerable_member()
        if cwes is None:
            cwes = sorted({cwe for listed in per_row for cwe in listed})
        for cwe in cwes:
            mask = np.array([cwe in listed for listed in per_row], bool)
            if not mask.any():
                raise ValueError(f"no row has {cwe}")
            yield cwe, mask

    def pairs(self) -> Pairs:
        """The pairs of these rows. Each must have one vulnerable and one fixed row here, which agree on
        `subtractive`."""
        members = {}  # pair id -> the row indices of its members
        for index, row in enumerate(self.rows):
            members.setdefault(row["pair_id"], []).append(index)
        ids = sorted(members)
        for pair in ids:
            labels = sorted(self.rows[index]["label"] for index in members[pair])
            flags = sorted({bool(self.rows[index]["subtractive"]) for index in members[pair]})
            if labels != [0, 1] or len(flags) != 1:
                raise ValueError(f"pair {pair} has labels {labels} and subtractive flags {flags}: a pair is "
                                 "one vulnerable and one fixed row with the same flag")
        vulnerable = [next(i for i in members[pair] if self.rows[i]["label"] == 1) for pair in ids]
        fixed = [next(i for i in members[pair] if self.rows[i]["label"] == 0) for pair in ids]
        subtractive = [bool(self.rows[i]["subtractive"]) for i in vulnerable]
        return Pairs(ids=np.array(ids, str), vulnerable=np.array(vulnerable, int), fixed=np.array(fixed, int),
                     subtractive=np.array(subtractive, bool))

    def __len__(self) -> int:
        return len(self.rows)

    def __iter__(self):
        return iter(self.rows)


def check_rows(dataset: str, rows: list[dict]) -> list[dict]:
    """`rows`, after checking what every analysis relies on: an eid is an integer and names one row, a label
    is 0 or 1, the language is known, a pair id names its dataset (so no pair is in two datasets), and a pair
    is one vulnerable and one fixed function in one split and language, both eligible or both ineligible."""
    for row in rows:
        if (type(row["eid"]) is not int or row["label"] not in (0, 1) or row["lang"] not in LANGUAGES
                or not row["pair_id"].startswith(f"{dataset}:")):
            raise ValueError(f"{dataset} manifest, function {row['eid']!r}: label {row['label']!r}, language "
                             f"{row['lang']!r}, pair id {row['pair_id']!r}. An eid is an integer, a label is "
                             f"0 or 1, a language is one of {sorted(LANGUAGES)}, and a pair id starts with "
                             f"'{dataset}:'")
    if len({row["eid"] for row in rows}) != len(rows):
        raise ValueError(f"{dataset} manifest: an eid names more than one function")
    members = {}  # pair id -> its rows
    for row in rows:
        members.setdefault(row["pair_id"], []).append(row)
    broken = [pair for pair, found in members.items()
              if sorted(row["label"] for row in found) != [0, 1]
              or len({(row["split"], LANGUAGES[row["lang"]], bool(row["eligible"])) for row in found}) != 1]
    if broken:
        raise ValueError(f"{dataset} manifest: {len(broken)} pairs are not one vulnerable and one fixed "
                         f"function of one split, language and eligibility (the first: {broken[0]})")
    return rows


@dataclass(frozen=True)
class Pairs:
    """The pairs of some manifest rows in sorted-id order, each with the row index of its two members."""

    ids: np.ndarray  # the pair-id strings, sorted
    vulnerable: np.ndarray  # the row index of the vulnerable member
    fixed: np.ndarray  # the row index of the fixed member
    subtractive: np.ndarray  # bool: the fix removes or changes code (in an additive pair it only adds code)

    def subset(self, name: str) -> Pairs:
        """The "all", "subtractive" or "additive" pairs, order kept."""
        if name not in ("all", "subtractive", "additive"):
            raise ValueError(f"no subset {name!r}: the subsets are 'all', 'subtractive' and 'additive'")
        keep = np.ones(len(self), bool) if name == "all" else self.subtractive == (name == "subtractive")
        return Pairs(self.ids[keep], self.vulnerable[keep], self.fixed[keep], self.subtractive[keep])

    def __len__(self) -> int:
        return len(self.ids)
