"""PrimeVul TPR and realized FPR at the fixed thresholds (post L208, #fig-pv-operating-point).

operating_points.json supplies the model's answer. The pooled probe and character-scanner rows are
in 3d-tpr-at-1pct-fpr's operating_points.json. The probe denominators give the two test populations.
"""
from infra import MODELS
from infra.figures import Figure, grid

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import MultipleLocator
from matplotlib.transforms import blended_transform_factory


class PrimeVulOperatingPoint(Figure):
    image, post = "fig_pv_operating_point", "L208 #fig-pv-operating-point"
    size = (9.0, 3.9)
    also_reads = ("3d-tpr-at-1pct-fpr",)
    # Each panel compares the largest Qwen and Gemma.
    models = ("qwen2.5-coder-32b-instruct", "gemma-3-27b-it")
    percent = 100  # both axes are percentages
    series = ("probe", "char", "verbalized")
    title = "PrimeVul: TPR and realized FPR at a nominal 1% false-positive rate"
    y_labels = ("TPR (%) @ 1% FPR, global threshold", "FPR (realized, %)")

    def values(self) -> dict:
        answers = self.table("operating_points.json")
        operating = self.table("operating_points.json", of="3d-tpr-at-1pct-fpr")
        pooled = dict(dataset="primevul", slice="pooled")
        counts = []
        panels = {rate: {name: [] for name in self.series} for rate in ("tpr", "fpr")}
        for key in self.models:
            probe = operating.one(model=key, head="assistant_primed", **pooled)
            scanner = operating.one(model="char", head="function", **pooled)
            answer = answers.one(model=key, head="verbalized_p_yes", **pooled)
            for rate, panel in panels.items():
                for name, row in zip(self.series, (probe, scanner, answer)):
                    panel[name].append(self.percent * row[rate]["value"])
            counts.append((probe["tpr"]["denominator"], probe["fpr"]["denominator"]))
        if len(set(counts)) != 1:
            raise ValueError("the two probe rows must have the same positive and negative counts")
        positives, negatives = counts[0]
        return {"models": [MODELS[key].label for key in self.models], **panels,
                "positives": positives, "negatives": negatives}

    def draw(self, values, theme):
        hue = [theme.hue(MODELS[key]) for key in self.models]
        tint = [theme.tint(MODELS[key]) for key in self.models]
        x, w = np.arange(len(self.models)), 0.25
        fig, (ax, axf) = self.canvas(self.size, columns=2)
        tpr, fpr = values["tpr"], values["fpr"]
        tpr_limit = max(tpr["probe"] + tpr["char"] + tpr["verbalized"]) * 1.35
        fpr_limit = max(fpr["probe"] + fpr["char"] + fpr["verbalized"] + [1.0]) * 1.35
        for a, panel, limit in ((ax, tpr, tpr_limit), (axf, fpr, fpr_limit)):
            gap = 0.08 * limit / tpr_limit
            styles = ((hue, hue, None, -w), (theme.bargray, theme.muted, None, 0), (hue, tint, r"\\\\", w))
            for name, (face, edge, hatch, off) in zip(self.series, styles):
                a.bar(x + off, panel[name], w, color=face, edgecolor=edge, lw=0.6, hatch=hatch, zorder=2)
                for i, value in enumerate(panel[name]):
                    a.text(i + off, value + gap, f"{value:.1f}", ha="center", va="bottom",
                           fontsize=7, color=theme.muted)
            a.set_xticks(x, values["models"], fontsize=8.5)
            for tick, colour in zip(a.get_xticklabels(), hue):
                tick.set_color(colour)
            a.set_ylim(0, limit)
            a.tick_params(axis="y", labelsize=8)
        ax.set_ylabel(self.y_labels[0], fontsize=8)
        self._ylabel_arrow(ax, "↑", theme)
        count = f"n = {values['positives']} positives / {values['negatives']} negatives"
        ax.text(0.015, 0.97, count, transform=ax.transAxes, ha="left", va="top",
                fontsize=6.8, color=theme.faint)
        grid(ax, theme, "y")
        axf.set_ylabel(self.y_labels[1], fontsize=8)
        self._ylabel_arrow(axf, "↓", theme)
        axf.yaxis.set_major_locator(MultipleLocator(0.5))
        axf.axhline(1.0, color=theme.faint, lw=0.8, ls="--", zorder=1)
        axf.text(0.015, 1.0 + 0.08 * fpr_limit / tpr_limit, "nominal 1%",
                 transform=blended_transform_factory(axf.transAxes, axf.transData),
                 ha="left", va="bottom", fontsize=7, color=theme.faint)
        grid(axf, theme, "y")
        fig.legend(handles=[
            Patch(facecolor=theme.accent, edgecolor=theme.accent, lw=0.6, label="probe"),
            Patch(facecolor=theme.bargray, edgecolor=theme.muted, lw=0.6, label="char 3-7gram"),
            Patch(facecolor=theme.accent, edgecolor=theme.light, lw=0.6, hatch=r"\\\\", label="verbalized")],
            fontsize=7.2, frameon=False, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 0.93))
        fig.suptitle(self.title, fontsize=11, fontweight="bold", y=0.995)
        fig.subplots_adjust(left=0.075, right=0.99, top=0.83, bottom=0.08, wspace=0.2)
        return fig

    def _ylabel_arrow(self, ax, glyph, theme):
        """Anchor an upright arrow to the upper end of the rotated axis label."""
        ax.annotate(glyph, xy=(0.5, 1.0), xycoords=ax.yaxis.label, xytext=(0, 2.5),
                    textcoords="offset points", ha="center", va="baseline", fontsize=8, color=theme.ink,
                    annotation_clip=False)
