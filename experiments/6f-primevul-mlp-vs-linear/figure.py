"""Token-level linear and MLP probe AUCs on PrimeVul (post L212, #fig-pv-mlp-vs-linear).

Both heads' AUCs with their intervals come from 2a-token-auc's token_auc.json.
This experiment holds their paired difference, which the published image omits.
"""
from infra import MODELS
from infra.figures import Figure, Point, grid, outline, whiskers

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import blended_transform_factory


class PrimeVulLinearAndMlp(Figure):
    image, post = "fig_pv_mlp_vs_linear", "L212 #fig-pv-mlp-vs-linear"
    size = (6.6, 3.6)
    also_reads = ("2a-token-auc",)
    # The two models trained on PrimeVul, Qwen first.
    models = ("qwen2.5-coder-7b-instruct", "gemma-3-12b-it")
    heads = {"linear": "linear", "mlp": "MLP"}
    title = "PrimeVul (C/C++): linear probe vs MLP probe"  # same file:52
    y_limits = (0.48, 0.74)  # same file:54

    def values(self) -> dict:
        table = self.table("token_auc.json", of="2a-token-auc")
        shared = dict(dataset="primevul", slice="pooled")
        return {"models": [MODELS[key].label for key in self.models],
                "heads": {head: [Point.of(table.one(model=key, head=head, **shared)["auc"])
                                 for key in self.models] for head in self.heads}}

    def draw(self, values, theme):
        hue = [theme.hue(MODELS[key]) for key in self.models]
        tint = [theme.tint(MODELS[key]) for key in self.models]
        x, w = np.arange(len(self.models), dtype=float), 0.32
        fig, ax = self.canvas(self.size)
        styles = ((hue, None, -0.5, hue), (tint, "////", 0.5, [theme.muted] * len(x)))
        for head, (face, hatch, mul, label_colours) in zip(self.heads, styles):
            points = values["heads"][head]
            at = x + mul * w
            ax.bar(at, [p.value for p in points], w, color=face, edgecolor=hue, lw=0.6, hatch=hatch, zorder=2)
            bars = whiskers(ax, at, points, theme, linewidth=0.7, cap=2, alpha=0.55)
            if head == "linear" or theme.name == "dark":
                outline(bars, theme, width=2.0, alpha=0.7)
            for i, p in enumerate(points):
                ax.text(at[i], p.high + 0.004, f"{p.value:.3f}", ha="center", va="bottom",
                        fontsize=6.6, color=label_colours[i])
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        ax.axhline(0.5, color=theme.faint, lw=0.8, ls="--", zorder=1)
        ax.text(1.008, 0.5, "chance", transform=trans, ha="left", va="center",
                fontsize=6.6, color=theme.faint)
        ax.set_xticks(x, values["models"], fontsize=8)
        for tick, colour in zip(ax.get_xticklabels(), hue):
            tick.set_color(colour)
        ax.set_xlim(x[0] - 0.6, x[-1] + 0.6)
        ax.set_ylim(*self.y_limits)
        ax.set_yticks(np.arange(0.50, 0.701, 0.05))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", labelsize=8)
        ax.set_ylabel("token-level AUC (live code)", fontsize=8)
        grid(ax, theme, "y")
        fig.legend(handles=[
            Patch(facecolor=theme.muted, edgecolor=theme.muted, lw=0.6, label=self.heads["linear"]),
            Patch(facecolor=theme.bargray, edgecolor=theme.muted, lw=0.6, hatch="////",
                  label=self.heads["mlp"])],
            fontsize=6.6, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 0.93),
            handlelength=1.6, columnspacing=1.6)
        fig.suptitle(self.title, fontsize=11, fontweight="bold", y=0.995)
        fig.subplots_adjust(left=0.1, right=0.9, top=0.83, bottom=0.09)
        return fig
