"""Token AUC by kind of vulnerability, per model (post L77, #fig-family).

family_auc.json gives the AUC of each family's vulnerable tokens against every other test token.
The blue tick is the model's AUC over all test tokens from 2a-token-auc's token_auc.json.
"""
from infra import MODELS
from infra.figures import Figure, Point, darkened, desaturated, grid
from infra.figures.charts import grouped_auc_bars

import numpy as np


class FamilyAUC(Figure):
    image, post = "fig_h_family", "L77 #fig-family"
    size = (7.4, 3.0)
    also_reads = ("2a-token-auc",)
    # Gemma by size with 12B before its base model, followed by Qwen (make_figs.py:43-51).
    models = ("gemma-3-1b-it", "gemma-3-4b-it", "gemma-3-12b-it", "gemma-3-12b-pt", "gemma-3-27b-it",
              "qwen2.5-coder-7b-instruct", "qwen2.5-coder-32b-instruct")
    # The published slices and their legend texts (make_figs.py:671-672).
    families = {"injection": "injection CWEs", "memory": "memory-safety CWEs"}
    y_limits = (0.45, 0.97)  # make_figs.py:694

    def values(self) -> dict:
        family = self.table("family_auc.json")
        pooled = self.table("token_auc.json", of="2a-token-auc")
        probe = dict(dataset="sven", head="linear")
        return {"models": [MODELS[key].label for key in self.models],
                "families": {name: [Point.of(family.one(model=key, slice=name, **probe)["auc"])
                                    for key in self.models] for name in self.families},
                "pooled": [pooled.one(model=key, slice="pooled", **probe)["auc"]["value"]
                           for key in self.models]}

    def draw(self, values, theme):
        fig, ax = self.canvas(self.size)
        x = np.arange(len(self.models))
        colour = {"injection": desaturated(theme.green, 0.85), "memory": desaturated(theme.brick, 0.85)}
        series = [(values["families"][name], dict(color=colour[name], label=label), darkened(colour[name]))
                  for name, label in self.families.items()]
        pooled = (values["pooled"], dict(color=theme.accent, lw=1.8, zorder=4, label="pooled (all CWEs)"))
        grouped_auc_bars(ax, theme, x, series, label_offset=0.008, pooled=pooled)
        ax.set_xticks(x, values["models"], fontsize=7.5, rotation=12)
        ax.set_ylim(*self.y_limits)
        ax.set_ylabel("token-level AUC (live code)", fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper center")
        grid(ax, theme, "y")
        fig.tight_layout()
        return fig
