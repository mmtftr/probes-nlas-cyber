"""Does the bigger head rank vulnerable tokens better than the linear head on the same SVEN test pairs?

The two pooled token AUCs are reported in 2a. Here each pair is resampled the same way for both heads
to give an interval for their difference (post L89-101).
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, stage
from infra.stats import Delta, PairWeights, auc_ci


class MlpVsLinear(Experiment):
    dataset = "sven"
    boot = PairWeights(seed=42, draws=10000, order="sorted pair ids")  # 2a draws 2,000 times

    @stage(writes="mlp_minus_linear.json")
    def analyze(self) -> Table:
        test = Manifest.load(self.dataset).eligible().test()
        table = Table(key=("dataset", "model"), bootstrap=self.boot)
        for model in MODELS.with_token_probe(self.dataset):
            tokens = TokenTable.load(self.dataset, model.tokenizer_family).test()
            aucs = {}
            for kind in ("linear", "mlp"):
                head = Head(self.dataset, model, kind)
                scores = head.test_scores().aligned_to(tokens, functions=test)
                aucs[kind] = auc_ci(tokens.labels, scores, pair_ids=tokens.pair_ids, boot=self.boot)
            linear, mlp = aucs["linear"], aucs["mlp"]
            delta = Delta.of(mlp, linear).with_interval()
            table.add(dataset=self.dataset, model=model.key, linear_auc=linear.value, mlp_auc=mlp.value,
                      pairs=len(mlp.pairs), delta=delta)
        return table
