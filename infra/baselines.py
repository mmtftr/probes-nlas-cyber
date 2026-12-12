"""Baselines that read only the code's text: scanners of single tokens and of whole functions.

`ScannerFitting` fits the token scanners. `TextScanners` reads their saved test scores for downstream
comparison stages. `FunctionScannerFitting` fits a scanner of whole functions: 6g's character scanner
and its token bags.
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, astuple, dataclass

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer, HashingVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from infra import paths
from infra.data import Manifest
from infra.inputs import input_file
from infra.stats import auc
from infra.tokens import TokenTable

SCANNERS = ("causal_char", "char48", "unigram")  # the kinds of text scanner


@dataclass(frozen=True)
class ScannerFitting:
    """How a token text scanner is fitted on one group of tokens (docs/METHODS.md, "Text scanners"): a
    logistic regression (L2, liblinear, at most 1,000 iterations) on features of each token's text, its C
    chosen by validation AUC."""

    window: int  # characters read before the token (causal_char, char48) and after it (char48)
    ngrams: tuple[int, int]  # the shortest and longest character n-grams that causal_char and char48 count
    hashed_features: int  # how many columns those n-grams are hashed into
    negatives_per_positive: int  # clean training tokens fitted on per vulnerable one, ...
    min_negatives: int  # ... but at least this many ...
    max_negatives: int  # ... and at most this many; all of them if there are fewer
    C_candidates: tuple[float, ...]  # liblinear's inverse regularisation strengths, tried in this order
    seed: int  # draws the sample of clean tokens, and is liblinear's random_state

    def fit(self, scanner: str, tokens: TokenTable, code: dict[int, str], mask: np.ndarray) -> FittedScanner:
        """Fit `scanner` on the training tokens of one group (`mask`: which tokens of the whole token table
        `tokens` are the group's; `code` maps an eid to its function's source), keep the C of best
        validation AUC, and score every test token with it."""
        if scanner not in SCANNERS:
            raise ValueError(f"no scanner {scanner!r}: the scanners are {SCANNERS}")
        training = tokens.trainable & mask
        validation = (tokens.split == "validation") & mask  # every validation token of the group
        test = tokens.split == "test"  # of every language, not only the group's
        sample = self._sample(training, tokens.labels)
        features = self._featurizer(scanner, tokens, code, training)
        sample_features, validation_features = features(sample), features(validation)
        test_features = features(test)
        validation_scores, test_scores, aucs = {}, {}, []
        for C in self.C_candidates:
            model = LogisticRegression(C=C, solver="liblinear", max_iter=1000, random_state=self.seed)
            model.fit(sample_features, tokens.labels[sample])
            validation_scores[C] = model.decision_function(validation_features)
            test_scores[C] = model.decision_function(test_features)
            aucs.append(auc(tokens.labels[validation], validation_scores[C]))
        best = aucs.index(max(aucs))  # the first of the best: a tie keeps the earlier candidate
        return FittedScanner(C=self.C_candidates[best], validation_auc=aucs[best],
                             trials=[[C, value] for C, value in zip(self.C_candidates, aucs)],
                             fit_tokens=len(sample), fit_positive=int(tokens.labels[sample].sum()),
                             test_scores=test_scores[self.C_candidates[best]],
                             validation_scores_by_C=validation_scores, test_scores_by_C=test_scores)

    def _sample(self, training: np.ndarray, labels: np.ndarray) -> np.ndarray:
        """The tokens fitted on, by index: every vulnerable training token, then a seeded sample of the clean
        ones in the order drawn (all of them, in table order, if they are few)."""
        positives = np.flatnonzero(training & labels)
        negatives = np.flatnonzero(training & ~labels)
        cap = min(self.max_negatives, max(self.negatives_per_positive * len(positives), self.min_negatives))
        if len(negatives) > cap:
            negatives = np.random.default_rng(self.seed).choice(negatives, cap, replace=False)
        return np.concatenate([positives, negatives])

    def _featurizer(self, scanner: str, tokens: TokenTable, code: dict[int, str],
                    training: np.ndarray) -> Callable[[np.ndarray], csr_matrix]:
        """The function that turns tokens (indices or a mask) into `scanner`'s features, one row per token:
        the counts of the hashed character n-grams of the token's text; or, for unigram, a single 1.0 in
        the column of the token's text (an empty row for a text no training token has)."""
        def texts(which: np.ndarray) -> list[str]:
            return self._texts(scanner, tokens, code, which)

        if scanner != "unigram":
            hashing = HashingVectorizer(analyzer="char", ngram_range=self.ngrams, alternate_sign=False,
                                        norm=None, n_features=self.hashed_features, dtype=np.float32)
            return lambda which: hashing.transform(texts(which))
        # One column per distinct text among all the group's training tokens, including clean tokens
        # left out of the negative sample.
        vocabulary = {text: column for column, text in enumerate(sorted(set(texts(training)) - {""}))}

        def one_hot(which: np.ndarray) -> csr_matrix:
            read = texts(which)
            found = [(row, vocabulary[text]) for row, text in enumerate(read) if text in vocabulary]
            rows, columns = zip(*found) if found else ([], [])
            return csr_matrix((np.ones(len(rows)), (rows, columns)), shape=(len(read), len(vocabulary)))
        return one_hot

    def _texts(self, scanner: str, tokens: TokenTable, code: dict[int, str], which: np.ndarray) -> list[str]:
        """The text `scanner` reads for the tokens `which` (indices or a mask): the token alone, white space
        at its ends removed (unigram); with the `window` characters before it (causal_char); or before and
        after it (char48)."""
        spans = zip(tokens.eid[which].tolist(), tokens.start[which].tolist(), tokens.end[which].tolist())
        if scanner == "unigram":
            return [code[eid][start:end].strip() for eid, start, end in spans]
        after = self.window if scanner == "char48" else 0
        return [code[eid][max(0, start - self.window):end + after] for eid, start, end in spans]

    def to_json(self) -> dict:
        """The fitting as a result file records it."""
        return asdict(self)


@dataclass(frozen=True)
class FittedScanner:
    """One scanner fitted on one group: the C chosen and the validation AUCs it was chosen by, how many
    tokens it was fitted on, and its test scores."""

    C: float  # the candidate of best validation AUC
    validation_auc: float  # its token AUC on the validation tokens of the group
    trials: list[list[float]]  # [C, validation AUC] of every candidate, in the order tried
    fit_tokens: int  # how many tokens it was fitted on
    fit_positive: int  # how many of those are vulnerable
    test_scores: np.ndarray  # float64, one per test token of the token table, every language
    validation_scores_by_C: dict[float, np.ndarray]  # one score per validation token of the fitted group
    test_scores_by_C: dict[float, np.ndarray]  # one score per test token, every language


@dataclass(frozen=True)
class TextScanners:
    """The saved test scores of the token text scanners of one dataset and tokenizer: for each kind of
    scanner and each group it was fitted on (all languages, or one), one float64 score per test token."""

    name: str  # the file the scores were read from, for messages
    language: np.ndarray  # the language of each test token
    saved: dict[str, np.ndarray]  # "<group>__<scanner>" -> one score per test token, e.g. "pooled__unigram"

    @classmethod
    def load(cls, dataset: str, tokenizer: str, tokens: TokenTable) -> TextScanners:
        """The scores saved for `tokens`, the test token table of `dataset` under `tokenizer` (same order),
        after checking every array holds one finite float64 score per token."""
        path = paths.text_scanner_scores(dataset, tokenizer)
        with np.load(input_file(path)) as saved:
            arrays = {name: saved[name] for name in saved.files}
        for name, scores in arrays.items():
            if scores.dtype != np.float64 or scores.shape != (len(tokens),) or not np.isfinite(scores).all():
                raise ValueError(f"{path.name}: {name} holds {scores.shape} {scores.dtype} scores, "
                                 f"{np.sum(~np.isfinite(scores))} not finite; expected {len(tokens)} finite "
                                 "float64 scores, one per test token")
        return cls(path.name, tokens.language, arrays)

    def scores(self, scanner: str, training: str) -> np.ndarray:
        """One score per test token from one kind of scanner (`scanner`, e.g. "char48"): the one fitted on
        all languages ("pooled"), or for each token the one fitted on its own language
        ("within_language")."""
        if training == "pooled":
            return self.fitted_on("pooled", scanner)
        if training != "within_language":
            raise ValueError(f"no training {training!r}: the trainings are 'pooled' and 'within_language'")
        scores = np.empty(len(self.language))
        for language in sorted(set(self.language)):
            own = self.language == language
            scores[own] = self.fitted_on(str(language), scanner)[own]  # each scanner scored every test token
        return scores

    def fitted_on(self, group: str, scanner: str) -> np.ndarray:
        """The scores of the `scanner` fitted on `group` ("pooled" or a language)."""
        name = f"{group}__{scanner}"
        if name not in self.saved:
            raise ValueError(f"{self.name}: no scanner {name!r}; the saved ones are {sorted(self.saved)}")
        return self.saved[name]


@dataclass(frozen=True)
class CharNgrams:
    """What a character scanner counts in a function's source text: its character n-grams, weighted by
    TF-IDF (an n-gram counts less the more functions hold it)."""

    analyzer: str  # "char": n-grams anywhere in the text; "char_wb": only inside words, never across a space
    ngrams: tuple[int, int]  # the shortest and longest n-grams counted
    max_features: int  # only this many n-grams are kept, the most frequent in the training functions

    def vectorizer(self, min_functions: int) -> TfidfVectorizer:
        """The scikit-learn object that turns texts into these features, not yet fitted."""
        return TfidfVectorizer(analyzer=self.analyzer, ngram_range=self.ngrams, min_df=min_functions,
                               max_features=self.max_features)


@dataclass(frozen=True)
class TokenBag:
    """What a token bag counts in a function: how often each token text occurs in it, whatever the order.
    A function is given as the list of its tokens' texts (`token_texts`)."""

    weighting: str  # "counts": the plain counts; "tfidf": a text counts less the more functions hold it

    def vectorizer(self, min_functions: int) -> CountVectorizer:
        """The scikit-learn object that turns lists of token texts into these features, not yet fitted."""
        if self.weighting not in ("tfidf", "counts"):
            raise ValueError(f"no weighting {self.weighting!r}: the weightings are 'tfidf' and 'counts'")
        vectorizer = TfidfVectorizer if self.weighting == "tfidf" else CountVectorizer
        # The analyzer hands the list back as it is: the texts are already split, and stay as written.
        return vectorizer(analyzer=lambda tokens: tokens, min_df=min_functions, lowercase=False,
                          token_pattern=None)


@dataclass(frozen=True)
class FunctionScannerFitting:
    """How a text scanner of whole functions is fitted (docs/METHODS.md, "Function-level text
    baselines"): a logistic regression (L2, lbfgs) on features counted in each function's text, the
    features and C chosen by validation AUC."""

    features: tuple[CharNgrams | TokenBag, ...]  # what is counted: the candidates, tried in this order
    min_functions: int  # a feature must occur in at least this many training functions
    C_candidates: tuple[float, ...]  # lbfgs's inverse regularisation strengths, tried in this order
    max_iterations: int  # of lbfgs
    # Only a scanner that needs a threshold sets the next three (`out_of_fold`).
    folds: int | None = None  # the out-of-fold scores of the fixed training functions come from this many ...
    fold_seed: int | None = None  # ... folds of the training groups, shuffled with this seed
    threshold_quantile: float | None = None  # the threshold is this quantile of the out-of-fold scores

    def fit(self, documents: dict[int, object], functions: Manifest) -> FittedFunctionScanner:
        """Fit a scanner on the training functions of `functions` (the eligible ones) for every entry of
        `features` and every C, keep the one of best validation AUC, and score the test functions with it.
        `documents` maps an eid to what is counted in: the source text, or the list of its token texts."""
        train, validation, test = functions.train(), functions.where(split="validation"), functions.test()
        train_documents = [documents[row["eid"]] for row in train]
        validation_documents = [documents[row["eid"]] for row in validation]
        best, trials = None, []
        for features in self.features:
            vectorizer = features.vectorizer(self.min_functions).fit(train_documents)  # training only
            train_features = vectorizer.transform(train_documents)
            validation_features = vectorizer.transform(validation_documents)
            for C in self.C_candidates:
                model = LogisticRegression(C=C, max_iter=self.max_iterations)
                model.fit(train_features, train.labels)
                validation_auc = auc(validation.labels, model.decision_function(validation_features))
                trials.append([*astuple(features), C, validation_auc])
                if best is None or validation_auc > best[0]:  # strictly better: a tie keeps the earlier
                    best = (validation_auc, features, C, vectorizer, model)
        validation_auc, features, C, vectorizer, model = best
        test_features = vectorizer.transform([documents[row["eid"]] for row in test])
        return FittedFunctionScanner(features=features, C=C, validation_auc=validation_auc, trials=trials,
                                     vocabulary=len(vectorizer.vocabulary_),
                                     test_scores=model.decision_function(test_features))

    def out_of_fold(self, fitted: FittedFunctionScanner, documents: dict[int, object],
                    functions: Manifest) -> np.ndarray:
        """The scores of the fixed training functions, fold by fold: the fixed functions of each fold's
        groups are scored by a scanner (the chosen features and C, its vocabulary counted anew) fitted on
        the other training functions."""
        if self.folds is None or self.fold_seed is None:
            raise ValueError("this fitting has no folds: only a scanner with a threshold is scored out "
                             "of fold")
        train = functions.train()
        labels = train.labels
        scores = []
        for out in train.held_out_folds(self.folds, self.fold_seed):
            training = [documents[row["eid"]] for row, keep in zip(train, ~out) if keep]
            fixed = [documents[row["eid"]] for row, keep in zip(train, out & (labels == 0)) if keep]
            vectorizer = fitted.features.vectorizer(self.min_functions).fit(training)
            model = LogisticRegression(C=fitted.C, max_iter=self.max_iterations)
            model.fit(vectorizer.transform(training), labels[~out])
            scores.append(model.decision_function(vectorizer.transform(fixed)))
        return np.concatenate(scores)

    def to_json(self) -> dict:
        """The fitting as a result file records it."""
        return asdict(self)


@dataclass(frozen=True)
class FittedFunctionScanner:
    """One fitted scanner of whole functions: the features and C chosen, the validation AUCs they were
    chosen by, and its test scores."""

    features: CharNgrams | TokenBag  # the chosen entry
    C: float
    validation_auc: float  # of the chosen features and C
    trials: list[list]  # [the features' fields..., C, validation AUC] of every candidate, in the order tried
    vocabulary: int  # how many features the chosen vectorizer kept
    test_scores: np.ndarray  # float64, one per test function, in manifest order


def token_texts(code: dict[int, str], spans: dict[int, np.ndarray]) -> dict[int, list[str]]:
    """Each function as the list of its tokens' texts, what a token bag counts: `spans` maps an eid to
    its tokens' character offsets; white space at a text's ends is removed and empty texts are dropped."""
    documents = {}
    for eid, text in code.items():
        words = (text[start:end].strip() for start, end in spans[eid].tolist())
        documents[eid] = [word for word in words if word]
    return documents
