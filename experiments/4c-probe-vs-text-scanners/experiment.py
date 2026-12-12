"""Does the probe beat a scanner that reads only the text around a token? (post L130-134)

Three text scanners score a token from the characters near it: `causal_char` reads the 48 characters before
the token and the token, `char48` also the 48 after it, `unigram` the token alone. Each is fitted once on
the training tokens of all languages ("pooled") and once per language ("within_language": a token gets the
score of its own language's scanner). For every token probe, slice, training and scanner: the token AUC of
both and their difference, with a paired test (docs/METHODS.md, "Paired differences and their family").
`fit_scanners` fits the token scanners and saves their test scores to store/scanners/ (or checks refit
consistency if already saved); `compare` compares every token probe against those scanner scores.
"""
import numpy as np

from infra import (Experiment, Head, Manifest, MODELS, Table, TokenTable, close, equal, fingerprint, gate,
                   paths, stage)
from infra.baselines import ScannerFitting, TextScanners
from infra.stats import Delta, Family, PairWeights, auc, auc_ci


class ProbeVsTextScanners(Experiment):
    datasets = ("sven", "primevul")
    tokenizers = ("qwen", "gemma")
    kinds = ("linear", "mlp")
    # Which scanner scores a token: the one fitted on all languages, or the one fitted on its own language.
    trainings = ("pooled", "within_language")
    scanners = ("causal_char", "char48", "unigram")
    # How a scanner is fitted (docs/METHODS.md, "Text scanners").
    fitting = ScannerFitting(
        window=48,  # characters read before the token, and for char48 also after it
        ngrams=(3, 5), hashed_features=2**18,  # causal_char and char48 count hashed character 3- to 5-grams
        negatives_per_positive=25, min_negatives=2000, max_negatives=60000,  # how many clean tokens are fitted on
        C_candidates=(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0),  # the best validation AUC wins
        seed=42)
    boot = PairWeights(seed=42, draws=20000, order="sorted pair ids")
    interval_draws = 2000
    family_interval_draws = 10000
    # The p-values and the family-wide intervals are corrected for every comparison of this experiment at
    # once: 252 on SVEN and 48 on PrimeVul (12 comparisons, each written four times: docs/METHODS.md).
    family = Family("every probe-against-scanner comparison of 4c", size=300)

    @stage(writes="scanner_selection.json")
    def fit_scanners(self) -> Table:
        """Fit every token text scanner; check consistency if scores are already saved, otherwise save
        them to store/scanners/ for `compare` and `6g`."""
        table = Table(key=("dataset", "tokenizer", "fitted_on", "scanner"), fitting=self.fitting)
        for dataset in self.datasets:
            code = Manifest.load(dataset).eligible().code  # the source text of each function, by eid
            for tokenizer in self.tokenizers:
                tokens = TokenTable.load(dataset, tokenizer)
                path = paths.text_scanner_scores(dataset, tokenizer)
                saved = TextScanners.load(dataset, tokenizer, tokens.test()) if path.exists() else None
                fitted_arrays = {}
                for fitted_on, mask in tokens.pooled_and_each_language():  # "pooled", then each language
                    for scanner in self.scanners:
                        fit = self.fitting.fit(scanner, tokens, code, mask)
                        fitted_arrays[f"{fitted_on}__{scanner}"] = fit.test_scores
                        if saved is not None:
                            self.refit_gives_the_saved_scores(f"{dataset}/{tokenizer}/{fitted_on}/{scanner}",
                                                              fit.test_scores, saved.fitted_on(fitted_on, scanner))
                        table.add(dataset=dataset, tokenizer=tokenizer, fitted_on=fitted_on, scanner=scanner,
                                  C=fit.C, validation_auc=fit.validation_auc, trials=fit.trials,
                                  fit_tokens=fit.fit_tokens, fit_positive=fit.fit_positive)
                if saved is None:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez(path, **fitted_arrays)
        return table

    @stage(writes=("probe_vs_scanners.json", "family_intervals.json"))
    def compare(self) -> tuple[Table, Table]:
        key = ("dataset", "model", "head", "slice", "training", "scanner")
        probe_vs_scanners = Table(key=key, bootstrap=self.boot, family=self.family,
                                  draws_used={"ci95": self.interval_draws, "p_raw": self.boot.draws})
        family_intervals = Table(key=key, bootstrap=self.boot, family=self.family,
                                 draws_used={"ci95": self.family_interval_draws,
                                             "ci_family": self.family_interval_draws})
        for row, probe_auc, scanner_auc in self.comparisons():
            delta = Delta.of(probe_auc, scanner_auc)  # same pairs, same draws: the difference draw by draw
            probe_vs_scanners.add(**row, probe_auc=probe_auc.first(self.interval_draws),
                                  scanner_auc=scanner_auc.first(self.interval_draws),
                                  delta=delta.with_p_value(self.family, interval_draws=self.interval_draws))
            family_intervals.add(**row, delta=delta.with_family_interval(
                self.family, interval_draws=self.family_interval_draws))
        self.family_is_complete(self.family, probe_vs_scanners)
        return probe_vs_scanners, family_intervals

    def comparisons(self):
        """Every comparison: what its row is about, and the token AUC of the probe and of the scanner on the
        same test tokens."""
        for dataset in self.datasets:
            test = Manifest.load(dataset).eligible().test()
            for model in MODELS.with_token_probe(dataset):
                tokens = TokenTable.load(dataset, model.tokenizer_family).test()   # live-code tokens only
                text_scanners = TextScanners.load(dataset, model.tokenizer_family, tokens)
                for kind in self.kinds:
                    head = Head(dataset, model, kind)
                    scores = head.test_scores().aligned_to(tokens, functions=test)
                    self.scores_match_training(head, tokens, scores)
                    for name, mask in tokens.pooled_and_each_language():
                        labels, pair_ids = tokens.labels[mask], tokens.pair_ids[mask]
                        probe = auc_ci(labels, scores[mask], pair_ids=pair_ids, boot=self.boot)
                        for training in self.trainings:
                            for scanner in self.scanners:
                                text_scores = text_scanners.scores(scanner, training)[mask]
                                scanner_auc = auc_ci(labels, text_scores, pair_ids=pair_ids, boot=self.boot)
                                yield (dict(dataset=dataset, model=model.key, head=kind, slice=name,
                                            training=training, scanner=scanner), probe, scanner_auc)

    @gate("a scanner fitted again gives the saved test scores, bit for bit", equal)
    def refit_gives_the_saved_scores(self, which, refit, saved):
        return fingerprint(refit), fingerprint(saved)

    @gate("the saved scores give the pooled test AUC recorded when the head was trained", close(1e-8))
    def scores_match_training(self, head, tokens, scores):
        return auc(tokens.labels, scores), head.training_record()["test"]["pooled"]["auc"]

    @gate("the table holds as many comparisons as the family was declared with", equal)
    def family_is_complete(self, family, table):
        return len(table.rows), family.size
