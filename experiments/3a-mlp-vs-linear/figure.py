"""Token-level AUC of linear and MLP heads on SVEN (post L101, #fig-mlp).

The two heads' AUCs with their intervals come from 2a-token-auc's token_auc.json.
This experiment holds the paired difference, which the published figure omits.
"""
from infra import MODELS
from infra.figures import Figure, Point, grid, size_arrow
from infra.figures.charts import MODELS_BY_SIZE, grouped_auc_bars

import numpy as np
from matplotlib.patches import Patch


class LinearAndMlp(Figure):
    image, post = "fig_g_mlp", "L101 #fig-mlp"
    size = (7.0, 2.9)
    also_reads = ("2a-token-auc",)
    # The six instruction-tuned models in size order.
    models = MODELS_BY_SIZE
    heads = {"linear": "linear probe", "mlp": "MLP head"}  # solid then hatched in make_figs.py:567-569
    y_limits = (0.45, 0.92)  # make_figs.py:588

    def values(self) -> dict:
        table = self.table("token_auc.json", of="2a-token-auc")
        pooled = dict(dataset="sven", slice="pooled")
        return {"models": [MODELS[key].label for key in self.models],
                "heads": {head: [Point.of(table.one(model=key, head=head, **pooled)["auc"])
                                 for key in self.models] for head in self.heads}}

    def draw(self, values, theme):
        hue = [theme.hue(MODELS[key]) for key in self.models]
        tint = [theme.tint(MODELS[key]) for key in self.models]
        x = np.arange(len(self.models))
        fig, ax = self.canvas(self.size)
        linear, mlp = (values["heads"][head] for head in self.heads)
        series = ((linear, dict(color=hue), hue),
                  (mlp, dict(color=tint, edgecolor=hue, lw=0.6, hatch="////"), theme.muted))
        grouped_auc_bars(ax, theme, x, series, label_offset=0.006)
        ax.set_xticks(x, values["models"], fontsize=7.5, rotation=12)
        ax.set_ylim(*self.y_limits)
        ax.set_ylabel("token-level AUC (live code)", fontsize=8)
        ax.legend(handles=[Patch(facecolor=theme.muted, label=self.heads["linear"]),
                           Patch(facecolor=theme.bargray, edgecolor=theme.muted, lw=0.6, hatch="////",
                                 label=self.heads["mlp"])],
                  fontsize=7.5, frameon=False, ncol=2, loc="upper left")
        size_arrow(ax, theme)
        grid(ax, theme, "y")
        fig.subplots_adjust(left=0.085, right=0.985, top=0.965, bottom=0.30)
        return fig
