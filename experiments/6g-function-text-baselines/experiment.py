"""How far does a function's text alone get at telling a vulnerable function from its fix? (post L198, L204)

Three baselines score a whole function without any model. The character scanner counts the character
n-grams of its source text. The token bag counts which token texts it holds, under a model's tokenizer.
A max-pooled token scanner gives it the highest score of its live-code tokens under one of 4c's token
scanners. For each, on both datasets: the example-level AUC, pooled and (SVEN) within each language, its
difference to the character scanner, and the difference of every example-level probe and answer to it.

`fit_char_scanner` fits the character scanner from source text and saves it to store/scanners/ (or checks
consistency if already saved) for 3b, 3c, 3d, 6d, and 6e. `token_bag` reads the two tokenizers and the
live-code token tables. `max_pooled_scanners` fits 4c's token scanners across all C candidates to score
validation and test functions. `against_probes` compares example-level probes and answers against the
text baselines.
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, equal, fingerprint, gate, paths, stage
from infra.baselines import (CharNgrams, FunctionScannerFitting, ScannerFitting, TextScanners, TokenBag,
                             token_texts)
from infra.detectors import assistant_probe, char_scanner, verbalized_answers
from infra.stats import Delta, PairWeights, at_quantile, auc, auc_ci
from infra.tokens import Tokenizer, in_order_among

import numpy as np  # after infra, which sets the number of threads before numpy loads


class FunctionTextBaselines(Experiment):
    datasets = ("sven", "primevul")
    by_language = ("sven",)  # the datasets with an AUC within each language; PrimeVul is all C/C++
    tokenizers = ("qwen", "gemma")
    prompts = ("primed", "neutral")  # of the probes on the assistant turn
    kinds = ("linear", "mlp")  # of the token probes
    scanners = ("char48", "causal_char", "unigram")  # 4c's token scanners
    # How the two scanners of whole functions are fitted (docs/METHODS.md, "Function-level text baselines").
    min_functions = 2  # a feature must occur in at least this many training functions
    C_candidates = (0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0)  # the best validation AUC wins
    max_iterations = 1000
    char_scanner = FunctionScannerFitting(
        # n-grams of 3 to 5 characters inside words, then of 3 to 5 and of 3 to 7 anywhere in the text
        features=(CharNgrams("char_wb", (3, 5), 50_000), CharNgrams("char", (3, 5), 100_000),
                  CharNgrams("char", (3, 7), 200_000)),
        min_functions=min_functions, C_candidates=C_candidates, max_iterations=max_iterations,
        folds=5, fold_seed=42, threshold_quantile=0.99)  # its threshold: 1% of the fixed functions above it
    # (the tokens counted, how they are weighted): "live" tokens are the live-code ones; "all" includes
    # comments and whitespace tokens too.
    token_bags = (("all", "tfidf"), ("live", "tfidf"), ("all", "counts"))
    # 4c's fitting of the token scanners.
    token_scanner = ScannerFitting(
        window=48, ngrams=(3, 5), hashed_features=2**18,
        negatives_per_positive=25, min_negatives=2000, max_negatives=60000,
        C_candidates=(0.0003, 0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0), seed=42)
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")  # every AUC, over the same pairs

    @stage(writes=("char_scanner_selection.json", "char_scanner_auc.json"))
    def fit_char_scanner(self) -> tuple[Table, Table]:
        """Fit the character scanner; check consistency if already saved, else write to store/scanners/."""
        selection = Table(key=("dataset",), fitting=self.char_scanner)
        scores = Table(key=("dataset", "slice"), bootstrap=self.boot)
        for dataset in self.datasets:
            functions = Manifest.load(dataset).eligible()
            test, code = functions.test(), functions.code
            fit = self.char_scanner.fit(code, functions)
            out_of_fold = self.char_scanner.out_of_fold(fit, code, functions)
            threshold = at_quantile(out_of_fold, self.char_scanner.threshold_quantile)
            path = paths.char_scanner_scores(dataset)
            if path.exists():
                saved = char_scanner(dataset)
                self.refit_matches_saved(f"{dataset}/test", fit.test_scores, saved.scores.aligned_to(test))
                self.refit_matches_saved(f"{dataset}/out_of_fold", out_of_fold, saved.out_of_fold.scores)
                self.refit_matches_saved(f"{dataset}/threshold", threshold, saved.threshold)
            else:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez(path, eid=np.array([row["eid"] for row in test]), score=fit.test_scores,
                         threshold=np.float64(threshold), oof_negatives=out_of_fold)
            selection.add(dataset=dataset, analyzer=fit.features.analyzer, ngrams=fit.features.ngrams,
                          max_features=fit.features.max_features, C=fit.C, validation_auc=fit.validation_auc,
                          trials=fit.trials)
            scores.add(dataset=dataset, slice="pooled", auc=self.function_auc(test, fit.test_scores))
            for language, estimate in self.auc_by_language(dataset, test, fit.test_scores):
                scores.add(dataset=dataset, slice=language, auc=estimate)
        return selection, scores

    @stage(writes=("token_bag.json", "token_bag_auc_by_language.json"))
    def token_bag(self) -> tuple[Table, Table]:
        """Fit the token bag of the post and its two variants, under both tokenizers."""
        key = ("dataset", "tokenizer", "tokens", "weighting")
        bags = Table(key=key, bootstrap=self.boot)
        slices = Table(key=(*key, "language"), bootstrap=self.boot)
        for dataset in self.datasets:
            functions = Manifest.load(dataset).eligible()
            test = functions.test()
            char = self.function_auc(test, char_scanner(dataset).scores.aligned_to(test))
            for tokenizer in self.tokenizers:
                spans = {"all": self.all_spans(functions, tokenizer),
                         "live": TokenTable.load(dataset, tokenizer).spans_by_function()}
                self.saved_tokens_are_this_tokenizers(f"{dataset}/{tokenizer}", spans["all"], spans["live"])
                for tokens, weighting in self.token_bags:
                    row = dict(dataset=dataset, tokenizer=tokenizer, tokens=tokens, weighting=weighting)
                    fit = self.token_bag_fit(functions, spans[tokens], weighting)
                    estimate = self.function_auc(test, fit.test_scores)
                    bags.add(**row, C=fit.C, validation_auc=fit.validation_auc, trials=fit.trials,
                             vocabulary=fit.vocabulary, auc=estimate,
                             minus_char=Delta.of(estimate, char).with_interval())
                    for language, within in self.auc_by_language(dataset, test, fit.test_scores):
                        slices.add(**row, language=language, auc=within)
        return bags, slices

    @stage(writes=("max_pooled_by_C.json", "max_pooled.json", "max_pooled_auc_by_language.json"))
    def max_pooled_scanners(self) -> tuple[Table, Table, Table]:
        """Score a function by its highest token score under each token scanner fitted on all languages:
        for every C tried, and for the C chosen in two ways."""
        key = ("dataset", "tokenizer", "scanner")
        by_C = Table(key=(*key, "C"))
        pooled = Table(key=(*key, "C_chosen_by"), bootstrap=self.boot)
        slices = Table(key=(*key, "language"), bootstrap=self.boot)
        for dataset in self.datasets:
            functions = Manifest.load(dataset).eligible()
            validation, test, code = functions.where(split="validation"), functions.test(), functions.code
            char = self.function_auc(test, char_scanner(dataset).scores.aligned_to(test))
            for tokenizer in self.tokenizers:
                tokens = TokenTable.load(dataset, tokenizer)
                validating, testing = tokens.validation(), tokens.test()
                path = paths.text_scanner_scores(dataset, tokenizer)
                saved = TextScanners.load(dataset, tokenizer, testing) if path.exists() else None
                mask = np.ones(len(tokens), bool)  # fit on all languages, as in 4c's pooled group
                for scanner in self.scanners:
                    row = dict(dataset=dataset, tokenizer=tokenizer, scanner=scanner)
                    fit = self.token_scanner.fit(scanner, tokens, code, mask)
                    if saved is not None:
                        stored = saved.fitted_on("pooled", scanner)
                        self.refit_matches_saved(f"{dataset}/{tokenizer}/{scanner}", fit.test_scores, stored)
                    else:
                        stored = fit.test_scores
                    validation_auc, highest = {}, {}  # by C: the functions' AUC; the test functions' scores
                    for C in self.token_scanner.C_candidates:
                        validation_highest = validating.max_per_function(fit.validation_scores_by_C[C],
                                                                         validation)
                        validation_auc[C] = auc(validation.labels, validation_highest)
                        highest[C] = testing.max_per_function(fit.test_scores_by_C[C], test)
                        by_C.add(**row, C=C, validation_auc=validation_auc[C],
                                 test_auc=auc(test.labels, highest[C]))
                    # The scanner as 4c chose and saved it (by its AUC over validation tokens), and the one
                    # of best AUC over validation functions (the first such C).
                    best_for_functions = max(validation_auc, key=validation_auc.get)
                    saved_highest = testing.max_per_function(stored, test)
                    for chosen_by, C, scores in (
                            ("token validation AUC", fit.C, saved_highest),
                            ("function validation AUC", best_for_functions, highest[best_for_functions])):
                        estimate = self.function_auc(test, scores)
                        pooled.add(**row, C_chosen_by=chosen_by, C=C, validation_auc=validation_auc[C],
                                   auc=estimate, minus_char=Delta.of(estimate, char).with_interval())
                    for language, within in self.auc_by_language(dataset, test, saved_highest):
                        slices.add(**row, language=language, auc=within)
        return by_C, pooled, slices

    @stage(writes=("probe_vs_baseline.json", "max_pooled_probe_vs_scanner.json"))
    def against_probes(self) -> tuple[Table, Table]:
        """Every example-level probe and answer against the token bag and the max-pooled scanners of both
        tokenizers; and every max-pooled token probe against the max-pooled scanners of its own tokenizer."""
        comparisons = Table(key=("dataset", "model", "score", "tokenizer", "baseline"), bootstrap=self.boot)
        max_pooled = Table(key=("dataset", "model", "head", "scanner"), bootstrap=self.boot)
        for dataset in self.datasets:
            functions = Manifest.load(dataset).eligible()
            test = functions.test()
            baselines = {}
            test_tokens = {}
            for tokenizer in self.tokenizers:
                # The post's token bag, fitted again (seconds): stages do not hand scores to each other.
                bag = self.token_bag_fit(functions, self.all_spans(functions, tokenizer), "tfidf")
                baselines[tokenizer, "token_bag"] = self.function_auc(test, bag.test_scores)
                test_tokens[tokenizer] = tokens = TokenTable.load(dataset, tokenizer).test()
                saved = TextScanners.load(dataset, tokenizer, tokens)
                for scanner in self.scanners:
                    highest = tokens.max_per_function(saved.fitted_on("pooled", scanner), test)
                    baselines[tokenizer, f"max_pooled_{scanner}"] = self.function_auc(test, highest)
            for model, score, probe in self.probe_aucs(dataset, test):
                for (tokenizer, baseline), estimate in baselines.items():
                    comparisons.add(dataset=dataset, model=model, score=score, tokenizer=tokenizer,
                                    baseline=baseline, delta=Delta.of(probe, estimate).with_interval())
            for model in MODELS.with_token_probe(dataset):
                tokens = test_tokens[model.tokenizer_family]
                for kind in self.kinds:
                    highest = Head(dataset, model, kind).test_scores().max_per_function(tokens, test)
                    probe = self.function_auc(test, highest)
                    for scanner in self.scanners:
                        estimate = baselines[model.tokenizer_family, f"max_pooled_{scanner}"]
                        max_pooled.add(dataset=dataset, model=model.key, head=kind, scanner=scanner,
                                       probe_auc=probe, scanner_auc=estimate,
                                       delta=Delta.of(probe, estimate).with_interval())
        return comparisons, max_pooled

    def function_auc(self, test: Manifest, scores):
        """The AUC of one score per test function, with the interval of `boot`."""
        return auc_ci(test.labels, scores, pair_ids=test.pair_ids, boot=self.boot)

    def auc_by_language(self, dataset: str, test: Manifest, scores):
        """Yield (language, the AUC within it), for a dataset of `by_language`; nothing for another."""
        if dataset in self.by_language:
            for language, mask in test.each_language():
                yield language, auc_ci(test.labels[mask], scores[mask], pair_ids=test.pair_ids[mask],
                                       boot=self.boot)

    def all_spans(self, functions: Manifest, tokenizer: str) -> dict:
        """eid -> the character offsets of every token of the function under `tokenizer`."""
        code = functions.code
        return dict(zip(code, Tokenizer.load(tokenizer).spans(list(code.values())), strict=True))

    def token_bag_fit(self, functions: Manifest, spans: dict, weighting: str):
        """Fit a token bag: each function is the texts of its tokens at `spans`, weighted as `weighting`."""
        fitting = FunctionScannerFitting(features=(TokenBag(weighting),), min_functions=self.min_functions,
                                         C_candidates=self.C_candidates, max_iterations=self.max_iterations)
        return fitting.fit(token_texts(functions.code, spans), functions)

    def probe_aucs(self, dataset: str, test: Manifest):
        """Yield (model, score name, AUC) of every probe on the assistant turn and every model's own answer
        saved for `dataset`."""
        for model in MODELS.with_assistant_probe(dataset):
            for prompt in self.prompts:
                scores = assistant_probe(dataset, model, prompt).scores.aligned_to(test)
                yield model.key, f"assistant_{prompt}", self.function_auc(test, scores)
        for model in MODELS.with_verbalized_answer(dataset):
            scores = verbalized_answers(dataset, model).only(test).scores
            yield model.key, "verbalized_p_yes", self.function_auc(test, scores)

    @gate("the refit gives the saved scores (or the saved threshold) bit for bit", equal)
    def refit_matches_saved(self, which, refit, saved):
        return fingerprint(np.asarray(refit)), fingerprint(np.asarray(saved))

    @gate("no function has saved live-code tokens that are not, in order, tokens of its tokenizer", equal)
    def saved_tokens_are_this_tokenizers(self, which, all_spans, live):
        return sum(not in_order_among(spans, all_spans[eid]) for eid, spans in live.items()), 0
