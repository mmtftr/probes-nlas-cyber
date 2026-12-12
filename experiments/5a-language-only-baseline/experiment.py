"""How far does knowing only the language get? (post L136-142; the share is also the "2/3" of L37)

Python functions of SVEN have a larger share of vulnerable tokens than its C/C++ functions, so a score that
knows nothing but a token's language already ranks tokens better than chance. `baseline`: the token AUC of
that score, per dataset and tokenizer. `margin_share`: (language AUC - 0.5) / (probe AUC - 0.5) for one
probe, the part of that probe's AUC above chance that language alone reaches.
"""
import numpy as np

from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, stage
from infra.stats import Estimate, PairWeights, auc_ci


class LanguageOnlyBaseline(Experiment):
    datasets = ("sven", "primevul")
    tokenizers = ("qwen", "gemma")
    probe = ("sven", "qwen2.5-coder-32b-instruct", "linear")  # the probe the share is taken of
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")

    @stage(writes="language_only_auc.json")
    def baseline(self) -> Table:
        table = Table(key=("dataset", "tokenizer"), bootstrap=self.boot)
        for dataset in self.datasets:
            for tokenizer in self.tokenizers:
                all_tokens = TokenTable.load(dataset, tokenizer)
                tokens = all_tokens.test()
                # A token's score: the share of vulnerable tokens among the tokens of its language that the
                # token probes train on (training functions of subtractive pairs).
                rates = {}
                for language in sorted(set(tokens.language)):
                    trained_on = all_tokens.trainable & (all_tokens.language == language)
                    rates[str(language)] = float(all_tokens.labels[trained_on].mean())
                scores = np.array([rates[language] for language in tokens.language])
                # Kept from what ran: test tokens in Python per test token in C/C++ (0 on PrimeVul).
                python, cpp = np.sum(tokens.language == "Python"), np.sum(tokens.language == "C/C++")
                table.add(dataset=dataset, tokenizer=tokenizer,
                          auc=auc_ci(tokens.labels, scores, pair_ids=tokens.pair_ids, boot=self.boot),
                          train_language_rates=rates, python_to_cpp_token_ratio=float(python / cpp))
        return table

    @stage(writes="margin_share.json")
    def margin_share(self) -> Table:
        dataset, model_key, kind = self.probe
        model = MODELS[model_key]
        test = Manifest.load(dataset).eligible().test()
        tokens = TokenTable.load(dataset, model.tokenizer_family).test()
        scores = Head(dataset, model, kind).test_scores().aligned_to(tokens, functions=test)
        probe = auc_ci(tokens.labels, scores, pair_ids=tokens.pair_ids, boot=self.boot)
        # What ran scored the language here as 1 for Python and 0 otherwise. On SVEN that ranks the tokens as
        # the rates of `baseline` do, so `language` has the AUC of its (sven, qwen) row.
        is_python = tokens.language == "Python"
        language = auc_ci(tokens.labels, is_python, pair_ids=tokens.pair_ids, boot=self.boot)
        # Chance is an AUC of 0.5. The share is taken draw by draw, so its interval is the ratio's own.
        margin_share = Estimate.from_draws((language.value - 0.5) / (probe.value - 0.5),
                                           (language.draws - 0.5) / (probe.draws - 0.5), probe.pairs)
        table = Table(key=("dataset", "model", "head"), bootstrap=self.boot)
        table.add(dataset=dataset, model=model.key, head=kind, probe_auc=probe, language_auc=language,
                  margin_share=margin_share)
        return table
