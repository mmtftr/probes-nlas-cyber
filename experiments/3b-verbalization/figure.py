"""Naive code-token reads against the model's answer (post L105, #fig-weak-example-probes).

answer_vs_char_scanner.json gives the AUC of the model's answer. The two probe reads come from
2c-example-level-naive's max_pool_auc.json and last_token_auc.json. The dashed line is the pooled
SVEN row of 6g-function-text-baselines' char_scanner_auc.json.
"""
from infra import MODELS
from infra.figures import Figure, Point
from infra.figures.charts import MODELS_BY_SIZE, example_auc_chart


class ProbeReadsAndAnswer(Figure):
    image, post = "fig_example_verbalized", "L105 #fig-weak-example-probes"
    size = (7.6, 3.6)
    also_reads = ("2c-example-level-naive", "6g-function-text-baselines")
    # The six chat models in size order.
    models = MODELS_BY_SIZE
    series = ("max_pool", "last_token", "verbalized")  # published make_figs.py:1266-1268
    y_limits = (0.4, 1.04)  # published make_figs.py:1289
    title = "Example-level AUC: code-token probe reads vs verbalized"  # published make_figs.py:1301

    # Legend exemplars in the published order (make_figs.py:1294-1299).
    legend = ("probe, max-pool over the function", "probe, final code token",
              "ask the model (verbalized yes/no)", "char n-gram on the text ({:.2f})")

    def values(self) -> dict:
        reads = {}
        for name in self.series[:2]:
            table = self.table(f"{name}_auc.json", of="2c-example-level-naive")
            reads[name] = [Point.of(table.one(dataset="sven", model=key, head="linear")["auc"])
                           for key in self.models]
        answer = self.table("answer_vs_char_scanner.json")
        reads["verbalized"] = [Point.of(answer.one(model=key)["auc"]) for key in self.models]
        scanner = self.table("char_scanner_auc.json", of="6g-function-text-baselines")
        return {"models": [MODELS[key].label for key in self.models], "reads": reads,
                "char": scanner.one(dataset="sven", slice="pooled")["auc"]["value"]}

    def draw(self, values, theme):
        return example_auc_chart(self, values, theme,
                                 label_height=lambda p: p.value + p.above + 0.006, legend_size=6.6)
