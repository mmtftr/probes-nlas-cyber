"""Token AUC per kind of vulnerability, and how many tokens each kind has (post L73-79).

Does a probe's token AUC depend on the kind of vulnerability or the language of the code? And how many
injection tokens are there per memory-safety token? A "family AUC" here ranks the vulnerable tokens of the
family's pairs against EVERY other live-code test token (clean tokens, and vulnerable tokens of other CWEs):
it is not an AUC within the family's own tokens.
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, stage
from infra.stats import Estimate, PairWeights, auc_ci, ratio_ci
import numpy as np


class CweFamilies(Experiment):
    datasets = ("sven", "primevul")
    kinds = ("linear", "mlp")
    tokenizers = ("qwen", "gemma")
    families = {"injection": frozenset({22, 78, 79, 89}), "memory": frozenset({125, 416, 476}),
                "memory_all": frozenset({125, 190, 416, 476, 787}),
                "CWE-089": frozenset({89}), "CWE-416": frozenset({416})}  # CWE numbers
    ratio_of = ("injection", "memory_all")
    mean_over = ("sven", "linear")  # the seven-model means: this dataset's models, this head
    mean_families = ("CWE-089", "CWE-416")
    mean_languages = ("Python", "C/C++")
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")

    def _in_family(self, tokens, cwes_by_pair, name):
        """Per token, whether its pair (its vulnerable function) has a CWE of the named family."""
        codes = self.families[name]
        return np.array([bool(cwes_by_pair[pair] & codes) for pair in tokens.pair_ids], bool)

    @stage(writes="family_auc.json")
    def family_auc(self) -> Table:
        table = Table(key=("dataset", "model", "head", "slice"), bootstrap=self.boot)
        for dataset in self.datasets:
            test = Manifest.load(dataset).eligible().test()
            cwes = test.cwe_numbers_by_pair()
            for model in MODELS.with_token_probe(dataset):
                tokens = TokenTable.load(dataset, model.tokenizer_family).test()
                for kind in self.kinds:
                    scores = Head(dataset, model, kind).test_scores().aligned_to(tokens, functions=test)
                    for name in self.families:
                        mask = self._in_family(tokens, cwes, name)
                        # A family with no test token here, or with tokens of one label only, gets no row
                        # (PrimeVul has no CWE-089 pair).
                        family_has_both_labels = len(np.unique(tokens.labels[mask])) == 2
                        if family_has_both_labels:
                            auc = auc_ci(tokens.labels & mask, scores,
                                         pair_ids=tokens.pair_ids, boot=self.boot)
                            table.add(dataset=dataset, model=model.key, head=kind, slice=name,
                                      auc=auc, pairs=len(auc.pairs))
        return table

    @stage(writes="seven_model_mean.json")
    def seven_model_mean(self) -> Table:
        """Per slice, the mean of the models' AUCs; its interval is that of the models' draws averaged draw by
        draw (the models share pairs and draws)."""
        dataset, kind = self.mean_over
        table = Table(key=("dataset", "slice"), bootstrap=self.boot)
        test = Manifest.load(dataset).eligible().test()
        cwes = test.cwe_numbers_by_pair()
        estimates = {name: [] for name in self.mean_families + self.mean_languages}  # slice -> one per model
        for model in MODELS.with_token_probe(dataset):
            tokens = TokenTable.load(dataset, model.tokenizer_family).test()
            scores = Head(dataset, model, kind).test_scores().aligned_to(tokens, functions=test)
            # A family's vulnerable tokens against all other test tokens, over all test pairs (as family_auc).
            for name in self.mean_families:
                positive = tokens.labels & self._in_family(tokens, cwes, name)
                estimates[name].append(auc_ci(positive, scores, pair_ids=tokens.pair_ids, boot=self.boot))
            # A language's own tokens and pairs only (as 2a's language rows).
            for name in self.mean_languages:
                mask = tokens.language == name
                estimates[name].append(auc_ci(tokens.labels[mask], scores[mask],
                                              pair_ids=tokens.pair_ids[mask], boot=self.boot))
        for name, per_model in estimates.items():
            table.add(dataset=dataset, slice=name, models=len(per_model), auc=Estimate.mean_of(per_model))
        return table

    @stage(writes="injection_to_memory_tokens.json")
    def token_ratio(self) -> Table:
        table = Table(key=("dataset", "tokenizer", "tokens"), bootstrap=self.boot)
        for dataset in self.datasets:
            cwes = Manifest.load(dataset).eligible().test().cwe_numbers_by_pair()
            for tokenizer in self.tokenizers:
                tokens = TokenTable.load(dataset, tokenizer).test()
                injection, memory = (self._in_family(tokens, cwes, name) for name in self.ratio_of)
                populations = (("all_live", np.ones(len(tokens), bool)), ("strict_positive", tokens.labels))
                for population, mask in populations:
                    ratio = ratio_ci(injection & mask, memory & mask,
                                     pair_ids=tokens.pair_ids, boot=self.boot)
                    table.add(dataset=dataset, tokenizer=tokenizer, tokens=population, ratio=ratio)
        return table
