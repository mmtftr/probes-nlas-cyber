"""Example-level AUC of the token probes, the naive way (post L81-87).

A probe scores tokens. There are two simple scores for a whole function: its highest token score
(`max_pool`), and its score at the last token (`last_token`). How well does each rank the vulnerable
functions of the test set above the fixed ones? Reads the test scores written by 1a-token-probes.
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, close, gate, stage
from infra.stats import PairWeights, auc, auc_ci


class ExampleLevelNaive(Experiment):
    datasets = ("sven", "primevul")
    kinds = ("linear", "mlp")
    boot = PairWeights(seed=42, draws=2000, order="sorted pair ids")

    @stage(writes="max_pool_auc.json")
    def max_pool(self) -> Table:
        table = Table(key=("dataset", "model", "head"), bootstrap=self.boot)
        for dataset in self.datasets:
            test = Manifest.load(dataset).eligible().test()
            for model in MODELS.with_token_probe(dataset):
                tokens = TokenTable.load(dataset, model.tokenizer_family).test()
                for kind in self.kinds:
                    head = Head(dataset, model, kind)
                    highest = head.test_scores().max_per_function(tokens, test)
                    self.scores_match_training(head, test, highest)
                    table.add(dataset=dataset, model=model.key, head=kind,
                              auc=auc_ci(test.labels, highest, pair_ids=test.pair_ids, boot=self.boot))
        return table

    @stage(writes="last_token_auc.json")
    def last_token(self) -> Table:
        """The other simple score of a function: the probe's score at its last token (the linear heads on
        SVEN)."""
        table = Table(key=("dataset", "model", "head"), bootstrap=self.boot)
        test = Manifest.load("sven").eligible().test()
        for model in MODELS.with_token_probe("sven"):
            tokens = TokenTable.load("sven", model.tokenizer_family).test()
            last = Head("sven", model, "linear").test_scores().last_per_function(tokens, test)
            table.add(dataset="sven", model=model.key, head="linear",
                      auc=auc_ci(test.labels, last, pair_ids=test.pair_ids, boot=self.boot))
        return table

    @gate("the saved scores give the max-pool test AUC recorded when the head was trained", close(1e-8))
    def scores_match_training(self, head, test, highest):
        return auc(test.labels, highest), head.training_record()["test_function_detection"]["auc"]
