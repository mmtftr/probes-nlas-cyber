"""Token AUC of every token probe on its own test set (post L69-71, L144-146, L210-212).

How well does a probe rank vulnerable tokens above clean ones on held-out code, over all test
tokens and within each language? Reads the test scores written by 1a-token-probes.
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, close, gate, stage
from infra.stats import PairWeights, auc, auc_ci


class TokenAUC(Experiment):
    datasets = ("sven", "primevul")
    kinds = ("linear", "mlp")
    # Resample whole pairs: 2,000 multinomial weight vectors over the pairs of the slice,
    # pairs in sorted-id order, a fresh seed-42 generator for every estimate.
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")

    @stage(writes="token_auc.json")
    def analyze(self) -> Table:
        table = Table(key=("dataset", "model", "head", "slice"), bootstrap=self.boot)
        for dataset in self.datasets:
            test = Manifest.load(dataset).eligible().test()
            for model in MODELS.with_token_probe(dataset):
                tokens = TokenTable.load(dataset, model.tokenizer_family).test()   # live-code tokens only
                for kind in self.kinds:
                    head = Head(dataset, model, kind)
                    scores = head.test_scores().aligned_to(tokens, functions=test)
                    self.scores_match_training(head, tokens, scores)
                    for name, mask in tokens.pooled_and_each_language():
                        table.add(dataset=dataset, model=model.key, head=kind, slice=name,
                                  auc=auc_ci(tokens.labels[mask], scores[mask],
                                             pair_ids=tokens.pair_ids[mask], boot=self.boot))
        return table

    @gate("the saved scores give the pooled test AUC recorded when the head was trained", close(1e-8))
    def scores_match_training(self, head, tokens, scores):
        return auc(tokens.labels, scores), head.training_record()["test"]["pooled"]["auc"]
