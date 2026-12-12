"""Does a linear token probe trained on SVEN find the vulnerable tokens of PrimeVul test functions?

For two models, probes trained on all SVEN (sven), its C/C++ functions (sven_cpp), or PrimeVul score the
test tokens of each of the three sets. A cell is one probe's token AUC on one test set.

matched_layer reports the matched-layer transfer grid quoted in the post (L171-173). At each of the model's
two linear head layers (1a-token-probes), training and scoring use the same layer on the GPU. The head
there is used as saved; the other probes, including the C/C++ probe at both layers, are fitted there with
C chosen from 0.1, 1 and 10 by validation AUC.

also_in_primevul_training counts SVEN C/C++ test pairs with a copy in PrimeVul training. This overlap is
why the post omits transfer from PrimeVul to SVEN.
"""
import re

import numpy as np

from infra import Experiment, Head, MODELS, Manifest, Table, TokenTable, equal, gate, stage
from infra.heads import disagreeing_aucs, matched_transfer_grid, transfer_scores
from infra.stats import PairIndices, auc, auc_ci


class TransferFromSven(Experiment):
    # A training set or test set maps to its dataset and language. None includes every language.
    populations = {"sven": ("sven", None), "sven_cpp": ("sven", "C/C++"), "primevul": ("primevul", None)}
    minimum_correlation = 0.99
    maximum_auc_drift = 0.005
    # Both layers of each model's own linear heads (1a-token-probes).
    head_layers = {"gemma-3-12b-it": {"sven": 24, "primevul": 17},
                   "qwen2.5-coder-7b-instruct": {"sven": 13, "primevul": 15}}
    boot = PairIndices(seed=42, draws=1000)

    def test_tokens(self, model, target):
        """The live-code test tokens of the target population, under this model's tokenizer."""
        dataset, language = self.populations[target]
        tokens = TokenTable.load(dataset, model.tokenizer_family).test()
        return tokens if language is None else tokens.in_language(language)

    @stage(writes="matched_layer.json")
    def matched_layer(self) -> Table:
        table = Table(key=("model", "layer", "source", "target"), bootstrap=self.boot, point="mann-whitney")
        for model in MODELS.with_token_probe("primevul"):
            layers = self.head_layers[model.key]
            self.layers_are_the_heads(model)
            targets = {name: self.test_tokens(model, name) for name in self.populations}
            points, recorded = {}, {}
            for layer in sorted(set(layers.values())):
                grid = matched_transfer_grid(model, layer)
                recorded.update({(r["layer"], r["source"], r["target"]): r["auc"] for r in grid})
                for source in self.populations:
                    for target, tokens in targets.items():
                        points[layer, source, target] = self.matched_cell(table, model, layer, source, target,
                                                                         tokens)
            self.cell_aucs_match_run(model, points, recorded)
        return table

    def matched_cell(self, table, model, layer, source, target, tokens):
        own = self.head_layers[model.key].get(source) == layer
        scores = transfer_scores(model, layer, source, target).aligned_to(tokens)
        estimate = auc_ci(tokens.labels, scores, pair_ids=tokens.pair_ids, boot=self.boot,
                          point="mann-whitney")
        if own and source == target and estimate.value is not None:
            head = Head(source, model, "linear")
            r, drift = self.rescoring(tokens, scores, self.saved_scores(head, tokens))
            self.rescoring_agrees_with_head(head, r, drift)
        table.add(model=model.key, layer=layer, source=source, target=target, auc=estimate,
                  probe="own head" if own else "refit", pairs=len(estimate.pairs),
                  tokens=len(tokens), positive_tokens=int(tokens.labels.sum()))
        return estimate.value if estimate.valid_draws else None

    @stage(writes="sven_cpp_test_pairs_in_primevul_train.json")
    def also_in_primevul_training(self) -> Table:
        table = Table(key=("dataset", "language", "split"),
                      rule="Either member has the same code as an eligible PrimeVul training function "
                           "after removing all whitespace.")
        test = Manifest.load("sven").eligible().test().in_language("C/C++")
        training = {without_whitespace(row["code"]) for row in Manifest.load("primevul").eligible().train()}
        matched = {row["pair_id"] for row in test if without_whitespace(row["code"]) in training}
        table.add(dataset="sven", language="C/C++", split="test", pairs=len(set(test.pair_ids)),
                  in_primevul_train=len(matched))
        return table

    @gate("the matched layers are those of the model's own linear heads", equal)
    def layers_are_the_heads(self, model):
        recorded = {ds: Head(ds, model, "linear").training_record()["config"]["layer"]
                    for ds in ("sven", "primevul")}
        return self.head_layers[model.key], recorded

    def saved_scores(self, head, tokens):
        test = Manifest.load(head.dataset).eligible().test()
        return head.test_scores().aligned_to(tokens, functions=test)

    def rescoring(self, tokens, scores, saved):
        return float(np.corrcoef(scores, saved)[0, 1]), auc(tokens.labels, scores) - auc(tokens.labels, saved)

    @gate("every transfer cell has the AUC the run recorded, to less than 1e-12", equal)
    def cell_aucs_match_run(self, model, points, recorded):
        return disagreeing_aucs(points, recorded, 1e-12), []

    @gate("the rescored own-head diagonal meets correlation and AUC-drift thresholds against its saved head",
          equal)
    def rescoring_agrees_with_head(self, head, r, drift):
        return (r >= self.minimum_correlation, abs(drift) <= self.maximum_auc_drift), (True, True)


def without_whitespace(code):
    return re.sub(r"\s+", "", code)
