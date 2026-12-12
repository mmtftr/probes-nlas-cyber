"""The SVEN token probe and two lexical scanners (post L134, #fig-ladder).

probe_vs_scanners.json supplies the pooled Qwen 32B comparison, including all three intervals.
"""
from infra.figures import Figure, Point, grid

import numpy as np
from matplotlib.patches import Patch


class ProbeAndScanners(Figure):
    image, post = "fig_b_ladder", "L134 #fig-ladder"
    size = (6.9, 2.8)
    # The published make_figs.py:151-156 puts the probe last. Each entry names its scanner row and field.
    rows = (("token-unigram scanner", "unigram", "scanner_auc"),
            ("char-n-gram scanner", "char48", "scanner_auc"),
            ("activation probe (qwen 32B)", "char48", "probe_auc"))
    x_limits = (0.45, 0.92)  # published make_figs.py:168

    def values(self) -> dict:
        table = self.table("probe_vs_scanners.json")
        probe = dict(dataset="sven", model="qwen2.5-coder-32b-instruct", head="linear",
                     slice="pooled", training="pooled")
        return {label: Point.of(table.one(scanner=scanner, **probe)[field])
                for label, scanner, field in self.rows}

    def draw(self, values, theme):
        fig, ax = self.canvas(self.size)
        y = np.arange(len(self.rows))
        for i, (label, _, field) in enumerate(self.rows):
            p = values[label]
            colour = theme.gray if field == "scanner_auc" else theme.accent
            ax.barh(i, p.value, 0.6, color=colour, zorder=2)
            ax.errorbar(p.value, i, xerr=[[p.below], [p.above]], fmt="none", ecolor=theme.ebar,
                        elinewidth=0.9, capsize=2, zorder=3)
            ax.text(max(p.value, p.high) + 0.006, i, f"{p.value:.3f}", va="center", fontsize=7.5)
        ax.axvline(0.5, color=theme.faint, lw=0.8, ls="--")
        ax.text(0.5, -0.62, "chance", fontsize=7, color=theme.faint, ha="center")
        ax.set_yticks(y, list(values), fontsize=8)
        ax.set_xlim(*self.x_limits)
        ax.set_xlabel("token-level AUC", fontsize=8)
        ax.invert_yaxis()
        ax.legend(handles=[Patch(color=theme.gray, label="lexical baseline"),
                           Patch(color=theme.accent, label="probe")],
                  fontsize=7, frameon=False, loc="upper right")
        grid(ax, theme, "x")
        fig.tight_layout()
        return fig
