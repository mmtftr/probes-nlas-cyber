"""Example-level TPR at the fixed 1% FPR threshold on SVEN (post L116, #fig-operating-point).

operating_points.json gives the probe, scanner and answer rates by language and CWE.
The counts under the slices are the positive denominators of the Qwen probe.
"""
from infra import MODELS
from infra.figures import Figure, grid

import numpy as np
from matplotlib.patches import Patch


class TprByLanguageAndCwe(Figure):
    image, post = "fig_operating_point", "L116 #fig-operating-point"
    size = (7.8, 5.6)
    # The two panels run from Qwen to Gemma (make_figs.py:1323-1324).
    models = ("qwen2.5-coder-32b-instruct", "gemma-3-27b-it")
    # Pooled and by language first, then the injection and memory CWEs (make_figs.py:1298-1303).
    slices = (("pooled", "all", "agg"), ("Python", "Python", "lang"), ("C/C++", "C/C++", "lang"),
              ("CWE-089", "SQLi", "inj"), ("CWE-078", "cmd", "inj"), ("CWE-022", "path", "inj"),
              ("CWE-079", "XSS", "inj"), ("CWE-125", "OOB-rd", "mem"), ("CWE-416", "UAF", "mem"),
              ("CWE-476", "NULL", "mem"))
    # The global-threshold TPRs appear without intervals.
    series = {"probe": "assistant_primed", "char": "function", "verbalized": "verbalized_p_yes"}
    y_limits = (0, 1.14)  # make_figs.py:1350
    title = "Example-level TPR at a 1% false-positive rate, by language and CWE"  # make_figs.py:1378

    def values(self) -> dict:
        table = self.table("operating_points.json")
        panels = {}
        for key in self.models:
            rates = {}
            for name, head in self.series.items():
                model = "char" if name == "char" else key
                rates[name] = [table.one(dataset="sven", model=model, head=head, slice=s)["tpr"]["value"]
                               for s, _, _ in self.slices]
            panels[MODELS[key].label] = rates
        qwen_probe = dict(dataset="sven", model=self.models[0], head=self.series["probe"])
        counts = [table.one(slice=s, **qwen_probe)["tpr"]["denominator"] for s, _, _ in self.slices]
        return {"panels": panels, "slices": [label for _, label, _ in self.slices], "counts": counts}

    def draw(self, values, theme):
        colours = {"agg": None, "lang": None, "inj": theme.green, "mem": theme.brick}
        x, w = np.arange(len(self.slices)), 0.27
        fig, axes = self.canvas(self.size, rows=2, sharex=True)
        for ax, key, (label, rates) in zip(axes, self.models, values["panels"].items()):
            hue, tint = theme.hue(MODELS[key]), theme.tint(MODELS[key])
            styles = ((hue, hue, None, -w), (theme.bargray, theme.muted, None, 0), (hue, tint, r"\\\\", w))
            for name, (face, edge, hatch, off) in zip(self.series, styles):
                ax.bar(x + off, rates[name], w, color=face, edgecolor=edge, lw=0.6, hatch=hatch, zorder=2)
                for i, v in enumerate(rates[name]):
                    ax.text(i + off, v + 0.02, "1.0" if v >= 0.995 else f"{v:.2f}"[1:],
                            ha="center", fontsize=5.3, color=theme.muted)
            for xi in (2.5, 6.5):
                ax.axvline(xi, color=theme.sep, lw=0.8, zorder=1)
            ax.set_ylim(*self.y_limits)
            ax.set_yticks([0, 0.5, 1.0])
            ax.set_ylabel("TPR @ 1% FPR", fontsize=8)
            ax.text(0.012, 1.02, label, transform=ax.transAxes, fontsize=10, fontweight="bold",
                    color=hue, va="top")
            grid(ax, theme, "both")
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(values["slices"], fontsize=7.8)
        for tick, (_, _, group) in zip(axes[1].get_xticklabels(), self.slices):
            if colours[group]:
                tick.set_color(colours[group])
        for i, count in enumerate(values["counts"]):
            axes[1].text(i, -0.20, f"n={count}", ha="center", va="top", fontsize=5.8,
                         color=theme.faint, transform=axes[1].get_xaxis_transform())
        axes[0].text(1.5, 1.14, "by language", ha="center", fontsize=6.6, color=theme.faint, style="italic")
        axes[0].text(4.5, 1.14, "injection CWEs", ha="center", fontsize=6.6, color=theme.green,
                     style="italic")
        axes[0].text(8.0, 1.14, "memory CWEs", ha="center", fontsize=6.6, color=theme.brick, style="italic")
        fig.legend(handles=[
            Patch(facecolor=theme.accent, label="probe (vulnerability prompt)"),
            Patch(facecolor=theme.bargray, edgecolor=theme.muted, lw=0.6,
                  label="char n-gram (lexical baseline)"),
            Patch(facecolor=theme.accent, edgecolor=theme.light, lw=0.6, hatch=r"\\\\",
                  label="ask the model (verbalized)")],
            fontsize=7, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.945))
        fig.suptitle(self.title, fontsize=11, fontweight="bold", y=0.995)
        fig.subplots_adjust(left=0.085, right=0.99, top=0.86, bottom=0.155, hspace=0.18)
        return fig
