"""Assistant-turn probes against answers and the character scanner (post L109, #fig-strong-example-probes).

probe_vs_char_scanner.json supplies the two prompts' AUCs. 3b-verbalization's
answer_vs_char_scanner.json supplies the answers. The dashed line comes from
6g-function-text-baselines' char_scanner_auc.json on the pooled SVEN test set.
"""
from infra import MODELS
from infra.figures import Figure, Point
from infra.figures.charts import MODELS_BY_SIZE, example_auc_chart


class AssistantTurnProbe(Figure):
    image, post = "fig_commit_honest", "L109 #fig-strong-example-probes"
    size = (7.6, 3.6)
    also_reads = ("3b-verbalization", "6g-function-text-baselines")
    # The six chat models with both prompts, in size order.
    models = MODELS_BY_SIZE
    series = ("verbalized", "neutral", "primed")  # left to right in make_figs.py:1202-1204
    y_limits = (0.4, 1.04)  # make_figs.py:1226
    title = "Commit-position probe vs verbalized vs char n-gram (example-level AUC)"  # make_figs.py:1236

    # Legend exemplars in the published order (make_figs.py:1229-1234).
    legend = ("probe (vulnerability prompt)", "probe (neutral prompt)",
              "ask the model (verbalized yes/no)", "char n-gram on the text ({:.2f})")

    def values(self) -> dict:
        probes = self.table("probe_vs_char_scanner.json")
        answer = self.table("answer_vs_char_scanner.json", of="3b-verbalization")
        reads = {"verbalized": [Point.of(answer.one(model=key)["auc"]) for key in self.models]}
        for prompt in self.series[1:]:
            reads[prompt] = [Point.of(probes.one(model=key, prompt=prompt)["auc"]) for key in self.models]
        scanner = self.table("char_scanner_auc.json", of="6g-function-text-baselines")
        return {"models": [MODELS[key].label for key in self.models], "reads": reads,
                "char": scanner.one(dataset="sven", slice="pooled")["auc"]["value"]}

    def draw(self, values, theme):
        return example_auc_chart(self, values, theme,
                                 label_height=lambda p: p.value + 0.012, legend_size=6.4)
