"""Does a probe rank the vulnerable function above its own fix? (post L159-165; appendix L242)

In a subtractive pair the fix removes or changes code; in an additive pair it only adds code (a guard), so
the vulnerable function has no token to mark as vulnerable. Pair ranking asks, pair by pair, whether the
vulnerable function gets the higher maximum token score. Reads the test scores written by 1a-token-probes.
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, stage
from infra.stats import PairIndices, win_rate_ci, wins


class AdditivePairs(Experiment):
    datasets = ("sven", "primevul")
    kinds = ("linear", "mlp")
    subsets = ("all", "subtractive", "additive")
    # Resample pairs: 2,000 times, draw as many pairs as the subset has, with replacement, from the
    # subset's pairs in sorted-id order; a fresh seed-42 generator for every estimate. This is the same
    # resampling as PairWeights (2a, 2c), drawn as positions instead of counts: what ran used both, and
    # the two give different random numbers.
    boot = PairIndices(seed=42, draws=2000)

    @stage(writes="pair_ranking.json")
    def ranking(self) -> Table:
        table = Table(key=("dataset", "model", "head", "subset"), bootstrap=self.boot)
        for dataset in self.datasets:
            test = Manifest.load(dataset).eligible().test()
            test_pairs = test.pairs()   # per pair: where its vulnerable and its fixed function are in `test`
            for model in MODELS.with_token_probe(dataset):
                tokens = TokenTable.load(dataset, model.tokenizer_family).test()
                for kind in self.kinds:
                    highest = Head(dataset, model, kind).test_scores().max_per_function(tokens, test)
                    for subset in self.subsets:
                        pairs = test_pairs.subset(subset)
                        won = wins(highest[pairs.vulnerable], highest[pairs.fixed])   # 1, 1/2 on a tie, or 0
                        table.add(dataset=dataset, model=model.key, head=kind, subset=subset,
                                  pairs=len(pairs), ties=int((won == 0.5).sum()),
                                  pair_ranking=win_rate_ci(won, pair_ids=pairs.ids, boot=self.boot))
        return table
