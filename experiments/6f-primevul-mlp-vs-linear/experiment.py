"""Does the MLP improve token AUC over the linear head on the same PrimeVul test pairs? (post L210-212)

Both heads' saved token scores are compared with a paired pair-bootstrap (1,000 draws with Mann-Whitney
AUC and 10,000 draws with scikit-learn AUC).
"""
from infra import Experiment, Head, Manifest, MODELS, Table, TokenTable, stage
from infra.stats import Delta, PairIndices, auc_ci


class PrimeVulMlpVsLinear(Experiment):
    dataset = "primevul"
    boot = PairIndices(seed=42, draws=1000)
    later_boot = PairIndices(seed=42, draws=10000)

    @stage(writes="mlp_minus_linear.json")
    def analyze(self) -> Table:
        table = Table(key=("dataset", "model"), bootstrap=self.boot)
        for model in MODELS.with_token_probe(self.dataset):
            linear, mlp = self.head_aucs(model, self.boot, "mann-whitney")
            delta = Delta.of(mlp, linear).with_interval()
            table.add(dataset=self.dataset, model=model.key, linear_auc=linear.value, mlp_auc=mlp.value,
                      pairs=len(mlp.pairs), delta=delta)
        return table

    @stage(writes="mlp_minus_linear_10000_draws.json")
    def ten_thousand_draws(self) -> Table:
        table = Table(key=("dataset", "model"), bootstrap=self.later_boot, point="sklearn")
        for model in MODELS.with_token_probe(self.dataset):
            linear, mlp = self.head_aucs(model, self.later_boot, "sklearn")
            table.add(dataset=self.dataset, model=model.key, linear_auc=linear.value, mlp_auc=mlp.value,
                      pairs=len(mlp.pairs), delta=Delta.of(mlp, linear).with_interval())
        return table

    def head_aucs(self, model, boot, point):
        test = Manifest.load(self.dataset).eligible().test()
        tokens = TokenTable.load(self.dataset, model.tokenizer_family).test()
        aucs = []
        for kind in ("linear", "mlp"):
            scores = Head(self.dataset, model, kind).test_scores().aligned_to(tokens, functions=test)
            aucs.append(auc_ci(tokens.labels, scores, pair_ids=tokens.pair_ids, boot=boot, point=point))
        return aucs
