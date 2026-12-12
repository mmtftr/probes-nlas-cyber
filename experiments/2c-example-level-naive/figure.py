"""Token AUC against two ways to score a whole function (post L83, #fig-chance).

max_pool_auc.json and last_token_auc.json give the example-level bars and their intervals.
The dashed marks show each model's pooled linear token AUC from 2a-token-auc's token_auc.json.
"""
from infra import MODELS
from infra.figures import Figure, Point, grid, size_arrow, whiskers
from infra.figures.charts import MODELS_BY_SIZE

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch


class TokenAgainstExampleLevel(Figure):
    image, post = "fig_example_chance", "L83 #fig-chance"
    size = (7.4, 3.4)
    also_reads = ("2a-token-auc",)
    # The six chat models in size order.
    models = MODELS_BY_SIZE
    reads = ("max_pool", "last_token")  # make_figs.py:1136-1137
    y_limits = (0.4, 0.97)  # make_figs.py:1158
    title = "Token-level AUC vs example-level reads, per model"  # make_figs.py:1169

    # The grey legend describes the two reads and the floating mark (make_figs.py:1164-1166).
    legend = ("max-pool (rank by the function's top token)", "final code token",
              "token-level AUC (the headline number)")

    def values(self) -> dict:
        probe = dict(dataset="sven", head="linear")
        reads = {}
        for read in self.reads:
            table = self.table(f"{read}_auc.json")
            reads[read] = [Point.of(table.one(model=key, **probe)["auc"]) for key in self.models]
        tokens = self.table("token_auc.json", of="2a-token-auc")
        return {"models": [MODELS[key].label for key in self.models], "reads": reads,
                "token": [tokens.one(model=key, slice="pooled", **probe)["auc"]["value"]
                           for key in self.models]}

    def draw(self, values, theme):
        x, w = np.arange(len(self.models)), 0.34
        fig, ax = self.canvas(self.size)
        hue = [theme.hue(MODELS[key]) for key in self.models]
        tint = [theme.tint(MODELS[key]) for key in self.models]
        for read, face, hatch, off in zip(self.reads, (hue, tint), (None, "////"), (-0.5 * w, 0.5 * w)):
            points = values["reads"][read]
            ax.bar(x + off, [p.value for p in points], w, color=face, edgecolor=hue, lw=0.6,
                   hatch=hatch, zorder=2)
            whiskers(ax, x + off, points, theme, linewidth=0.8, cap=2, alpha=0.6)
            for i, p in enumerate(points):
                ax.text(i + off, p.value + p.above + 0.008, f"{p.value:.2f}", ha="center",
                        fontsize=6.4, color=hue[i])
        ax.hlines(values["token"], x - 0.36, x + 0.36, colors=theme.green, linestyles=(0, (4, 2)),
                  lw=2.0, zorder=4)
        for i, value in enumerate(values["token"]):
            ax.text(i, value + 0.013, f"{value:.2f}", ha="center", fontsize=6.4, color=theme.green)
        ax.axhline(0.5, color=theme.faint, lw=0.8, ls="--", zorder=1)
        ax.text(len(x) - 0.5, 0.508, "chance", fontsize=7, color=theme.faint, va="bottom", ha="right")
        ax.set_xticks(x, values["models"], fontsize=8)
        ax.set_ylim(*self.y_limits)
        ax.set_ylabel("AUC", fontsize=8)
        ax.legend(handles=[
            Patch(facecolor=theme.muted, label=self.legend[0]),
            Patch(facecolor=theme.bargray, edgecolor=theme.muted, lw=0.6, hatch="////", label=self.legend[1]),
            Line2D([0], [0], color=theme.green, ls="--", lw=2.0, label=self.legend[2])],
            fontsize=6.8, frameon=False, loc="upper center", ncol=3)
        size_arrow(ax, theme)
        fig.suptitle(self.title, fontsize=11, fontweight="bold")
        grid(ax, theme, "both")
        fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.26)
        return fig
