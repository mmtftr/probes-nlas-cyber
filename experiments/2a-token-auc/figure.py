"""Token AUC within each language, per model (post L146, #fig-withinlang).

token_auc.json supplies the Python and C/C++ bars and their intervals, and the pooled AUC tick.
"""
from infra import MODELS
from infra.figures import Figure, Point, grid
from infra.figures.charts import grouped_auc_bars

import numpy as np


class WithinLanguage(Figure):
    image, post = "fig_c_withinlang", "L146 #fig-withinlang"
    size = (7.4, 2.9)
    # Keep all seven in family order, including the base 12B after the chat 12B (make_figs.py:43-51).
    models = ("gemma-3-1b-it", "gemma-3-4b-it", "gemma-3-12b-it", "gemma-3-12b-pt", "gemma-3-27b-it",
              "qwen2.5-coder-7b-instruct", "qwen2.5-coder-32b-instruct")
    languages = ("Python", "C/C++")  # left and right bars in make_figs.py:188-189
    y_limits = (0.45, 0.95)  # make_figs.py:209

    def values(self) -> dict:
        table = self.table("token_auc.json")
        probe = dict(dataset="sven", head="linear")
        return {"models": [MODELS[key].label for key in self.models],
                "languages": {lang: [Point.of(table.one(model=key, slice=lang, **probe)["auc"])
                                     for key in self.models] for lang in self.languages},
                "pooled": [table.one(model=key, slice="pooled", **probe)["auc"]["value"]
                           for key in self.models]}

    def draw(self, values, theme):
        x = np.arange(len(self.models))
        fig, ax = self.canvas(self.size)
        py, cpp = (values["languages"][lang] for lang in self.languages)
        series = ((py, dict(color=theme.accent, label="within Python"), theme.accent),
                  (cpp, dict(color=theme.light, edgecolor=theme.accent, lw=0.6, label="within C/C++"),
                   theme.muted))
        pooled = (values["pooled"], dict(color=theme.brick, lw=1.6, zorder=3, label="all tokens"))
        grouped_auc_bars(ax, theme, x, series, label_offset=0.008, pooled=pooled)
        ax.set_xticks(x, values["models"], fontsize=7.5, rotation=12)
        ax.set_ylim(*self.y_limits)
        ax.set_ylabel("token-level AUC (live code)", fontsize=8)
        ax.legend(fontsize=7.5, frameon=False, ncol=3, loc="upper left")
        grid(ax, theme, "y")
        fig.tight_layout()
        return fig
