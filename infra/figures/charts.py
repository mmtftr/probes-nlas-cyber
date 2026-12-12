"""An estimated value, its vertical whisker, and the size arrow shared by the model comparisons."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from matplotlib import lines, patches

from infra.models import MODELS
from infra.figures.style import Theme, grid, keep_in_crop, outline


MODELS_BY_SIZE = ("gemma-3-1b-it", "gemma-3-4b-it", "qwen2.5-coder-7b-instruct", "gemma-3-12b-it",
                  "gemma-3-27b-it", "qwen2.5-coder-32b-instruct")


@dataclass(frozen=True)
class Point:
    """One plotted value and the ends of its 95% interval (None where the table has none)."""

    value: float
    low: float | None
    high: float | None

    @classmethod
    def of(cls, estimate: dict) -> Point:
        """Read the value and the two ends of a table estimate."""
        interval = estimate["ci95"]
        low, high = (None, None) if interval is None else interval
        return cls(estimate["value"], low, high)

    @property
    def below(self) -> float:
        """Length of the whisker below the point."""
        return self.value - self.low

    @property
    def above(self) -> float:
        """Length of the whisker above the point."""
        return self.high - self.value


def whiskers(ax, at, points, theme: Theme, *, linewidth: float, cap: float,
             alpha: float | None = None) -> list:
    """Draw the vertical intervals and return their cap and line artists for outlining."""
    if any(p.low is None or p.high is None for p in points):
        raise ValueError("every point drawn with whiskers needs an interval")
    lengths = [[p.below for p in points], [p.above for p in points]]
    bars = ax.errorbar(at, [p.value for p in points], yerr=lengths, fmt="none", ecolor=theme.ebar,
                       elinewidth=linewidth, capsize=cap, alpha=alpha, zorder=3)
    return list(bars.lines[1] + bars.lines[2])


def size_arrow(ax, theme: Theme) -> None:
    """The short model-size arrow under the axis, kept in the crop."""
    y, width = -0.30, 0.34
    x0, x1 = 0.5 - width / 2, 0.5 + width / 2
    arrow = ax.annotate("", xy=(x1, y), xytext=(x0, y), xycoords="axes fraction",
                        arrowprops=dict(arrowstyle="-|>", color=theme.faint, lw=0.9, mutation_scale=9),
                        annotation_clip=False)
    text = ax.text(0.5, y + 0.045, "model size", transform=ax.transAxes, ha="center", va="bottom",
                   fontsize=7, color=theme.faint)
    keep_in_crop(ax.figure, arrow.arrow_patch, text)


def grouped_auc_bars(ax, theme, x, series, *, label_offset, pooled=None):
    """Two bars per model, their intervals and labels, an optional pooled tick, and the chance line."""
    positions = (x - 0.18, x + 0.18)
    for at, (points, style, _) in zip(positions, series):
        ax.bar(at, [p.value for p in points], 0.34, zorder=2, **style)
    if pooled is not None:
        values, style = pooled
        ax.scatter(x, values, marker="_", s=220, **style)
    for at, (points, _, _) in zip(positions, series):
        whiskers(ax, at, points, theme, linewidth=0.7, cap=2, alpha=0.55)
    for i in range(len(x)):
        for at, (points, _, colours) in zip(positions, series):
            value = points[i].value
            colour = colours if isinstance(colours, str) else colours[i]
            label = ax.text(at[i], value + label_offset, f"{value:.2f}", ha="center",
                            fontsize=6.5, color=colour)
            outline([label], theme, width=2.4)
    ax.axhline(0.5, color=theme.faint, lw=0.8, ls="--")
    ax.text(0.02, 0.507, "chance", fontsize=7, color=theme.faint, transform=ax.get_yaxis_transform())


def example_auc_chart(figure, values, theme, *, label_height, legend_size):
    hue = [theme.hue(MODELS[key]) for key in figure.models]
    tint = [theme.tint(MODELS[key]) for key in figure.models]
    x, w = np.arange(len(figure.models)), 0.26
    fig, ax = figure.canvas(figure.size)
    for key, off in zip(figure.series, (-w, 0, w)):
        face, edge, hatch = (tint, hue, None) if off == 0 else (hue, hue, None)
        if key == "verbalized":
            face, edge, hatch = hue, tint, r"\\\\"
        points = values["reads"][key]
        ax.bar(x + off, [p.value for p in points], w, color=face, edgecolor=edge, lw=0.6,
               hatch=hatch, zorder=2)
        whiskers(ax, x + off, points, theme, linewidth=0.7, cap=2, alpha=0.55)
        for i, p in enumerate(points):
            ax.text(i + off, label_height(p), f"{p.value:.2f}", ha="center",
                    fontsize=5.9, color=hue[i])
    char = values["char"]
    ax.axhline(char, color=theme.muted, lw=1.3, ls="--", zorder=1)
    ax.axhline(0.5, color=theme.faint, lw=0.8, ls="--", zorder=1)
    ax.text(len(x) - 0.5, 0.508, "chance", fontsize=7, color=theme.faint, va="bottom", ha="right")
    ax.set_xticks(x, values["models"], fontsize=8)
    ax.set_ylabel("example-level AUC", fontsize=8)
    ax.set_ylim(*figure.y_limits)
    ax.legend(handles=[
        patches.Patch(facecolor=theme.accent, label=figure.legend[0]),
        patches.Patch(facecolor=theme.light, edgecolor=theme.accent, lw=0.6, label=figure.legend[1]),
        patches.Patch(facecolor=theme.accent, edgecolor=theme.light, lw=0.6, hatch=r"\\\\",
                      label=figure.legend[2]),
        lines.Line2D([0], [0], color=theme.muted, ls="--", lw=1.3,
                     label=figure.legend[3].format(char))],
        fontsize=legend_size, frameon=False, loc="upper left", ncol=2, borderaxespad=0.4)
    size_arrow(ax, theme)
    fig.suptitle(figure.title, fontsize=11, fontweight="bold")
    grid(ax, theme, "both")
    fig.subplots_adjust(left=0.085, right=0.985, top=0.88, bottom=0.26)
    return fig
