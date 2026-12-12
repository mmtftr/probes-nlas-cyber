"""SVEN C/C++ against PrimeVul (L200 #fig-pv-cpp-match) and PrimeVul baselines (L204 #fig-pv-commit-example).
probe_vs_char_scanner.json and probe_vs_answer.json give the PrimeVul probe and answer estimates.
3c-assistant-turn-probe and 3b-verbalization supply SVEN's C/C++ rows from their auc_by_language.json.
6g-function-text-baselines supplies char_scanner_auc.json, token_bag.json and max_pooled.json.
"""
from infra import MODELS
from infra.figures import Figure, Point, grid, outline, whiskers

import numpy as np
from matplotlib.patches import Patch
from matplotlib.ticker import FormatStrFormatter
from matplotlib.transforms import blended_transform_factory


class SvenCppAgainstPrimeVul(Figure):
    image, post = "fig_pv_cpp_match", "L200 #fig-pv-cpp-match"
    size = (9.0, 3.6)
    also_reads = ("3b-verbalization", "3c-assistant-turn-probe", "6g-function-text-baselines")
    # Qwen then Gemma, by size within each family.
    models = ("qwen2.5-coder-7b-instruct", "qwen2.5-coder-32b-instruct", "gemma-3-12b-it", "gemma-3-27b-it")
    tick_size = 7  # fit four model labels in each narrow panel
    datasets = {"sven_cpp": "SVEN within-C/C++", "primevul": "PrimeVul"}
    facets = {"probe": "probe", "answer": "verbalization", "char": "char-n-gram scanner"}
    title = "SVEN within-C/C++ vs PrimeVul: example-level AUC"
    y_limits = (0.44, 0.70)  # include the SVEN C/C++ whiskers

    def values(self) -> dict:
        def points(table, field, **row):
            return [Point.of(table.one(model=key, **row)[field]) for key in self.models]

        probe, answer = self.table("probe_vs_char_scanner.json"), self.table("probe_vs_answer.json")
        sven_probe = self.table("auc_by_language.json", of="3c-assistant-turn-probe")
        sven_answer = self.table("auc_by_language.json", of="3b-verbalization")
        scanner = self.table("char_scanner_auc.json", of="6g-function-text-baselines")
        return {"models": [MODELS[key].label for key in self.models], "facets": {
            "probe": {"sven_cpp": points(sven_probe, "auc", prompt="primed", language="C/C++"),
                      "primevul": points(probe, "auc", prompt="primed")},
            "answer": {"sven_cpp": points(sven_answer, "auc", language="C/C++"),
                       "primevul": points(answer, "answer_auc", prompt="primed")},
            "char": {"sven_cpp": [Point.of(scanner.one(dataset="sven", slice="C/C++")["auc"])],
                     "primevul": [Point.of(scanner.one(dataset="primevul", slice="pooled")["auc"])]}}}

    def draw(self, values, theme):
        hue = [theme.hue(MODELS[key]) for key in self.models]
        tint = [theme.tint(MODELS[key]) for key in self.models]
        w, pad, char_half = 0.42, 0.45, 0.6
        models = np.arange(len(self.models), dtype=float)
        span = len(models) - 1 + 2 * pad
        fig, axes = self.canvas(self.size, columns=3, sharey=True,
                                gridspec_kw=dict(width_ratios=[span, span, 2 * char_half], wspace=0.04))
        for ax, (facet, title) in zip(axes, self.facets.items()):
            x, faces, edge = models, (tint, hue), hue
            if facet == "char":
                x, edge = np.array([0.0]), [theme.muted]
                faces = (["#e4e4e4" if theme.name == "light" else "#a2a2a2"], [theme.bargray])
            for k, (dataset, face) in enumerate(zip(self.datasets, faces)):
                points = values["facets"][facet][dataset]
                at = x + (k - 0.5) * w
                ax.bar(at, [p.value for p in points], w, color=face, edgecolor=edge, lw=0.6, zorder=2)
                bars = whiskers(ax, at, points, theme, linewidth=0.7, cap=1.5, alpha=0.55)
                if (dataset == "primevul" and facet != "char") or theme.name == "dark":
                    outline(bars, theme, width=2.0, alpha=0.7)
                for i, p in enumerate(points):
                    ax.text(at[i], p.high + 0.002, f"{p.value:.3f}", ha="center", va="bottom",
                            fontsize=5.5, color=edge[i])
            ax.axhline(0.5, color=theme.faint, lw=0.8, ls="--", zorder=1)
            if facet == "char":
                ax.set_xticks([])
                ax.set_xlim(-char_half, char_half)
            else:
                ax.set_xticks(x, values["models"], fontsize=self.tick_size)
                for tick, colour in zip(ax.get_xticklabels(), hue):
                    tick.set_color(colour)
                ax.set_xlim(x[0] - pad, x[-1] + pad)
            ax.set_title(title, fontsize=9)
            grid(ax, theme, "y")
            if ax is not axes[0]:
                ax.tick_params(axis="y", length=0)
        first, last = axes[0], axes[-1]
        trans = blended_transform_factory(last.transAxes, last.transData)
        last.annotate("chance", xy=(1.0, 0.5), xycoords=trans, xytext=(3, 0), textcoords="offset points",
                      ha="left", va="center", fontsize=6.6, color=theme.faint, annotation_clip=False)
        first.set_ylabel("example-level AUC", fontsize=8)
        first.set_ylim(*self.y_limits)
        first.set_yticks(np.arange(self.y_limits[0], self.y_limits[1] + 0.001, 0.02))
        first.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        first.tick_params(axis="y", labelsize=8)
        fig.legend(handles=[Patch(facecolor=face, edgecolor=theme.accent, lw=0.6, label=label)
                            for face, label in zip((theme.light, theme.accent), self.datasets.values())],
                   fontsize=6.6, frameon=False, loc="upper center", ncol=2,
                   bbox_to_anchor=(0.5, 0.925), handlelength=1.6, columnspacing=1.6)
        fig.suptitle(self.title, fontsize=11, fontweight="bold", y=0.995)
        fig.subplots_adjust(left=0.07, right=0.94, top=0.76, bottom=0.08)
        return fig


class PrimeVulExampleLevel(Figure):
    image, post = "fig_pv_commit_example", "L204 #fig-pv-commit-example"
    size = (7.6, 3.6)
    also_reads = ("6g-function-text-baselines",)
    # Contiguous tokenizer families place the split lines over their own models.
    models = ("qwen2.5-coder-7b-instruct", "qwen2.5-coder-32b-instruct", "gemma-3-12b-it", "gemma-3-27b-it")
    scanner_whisker = False
    max_pooled_scanner = "unigram"  # highest by both test and validation AUC
    line_labels = {"token bag": "unigram\n0.55", "max-pooled": "max-pool\n0.49"}
    legend = ("probe (vulnerability prompt)", "probe (neutral prompt)", "verbalized P(yes)", "char 3-7gram")
    y_limits = (0.46, 0.64)
    title = "PrimeVul: example-level AUC at the assistant-turn token"

    def values(self) -> dict:
        probe, answer = self.table("probe_vs_char_scanner.json"), self.table("probe_vs_answer.json")
        scanner = self.table("char_scanner_auc.json", of="6g-function-text-baselines")
        bag = self.table("token_bag.json", of="6g-function-text-baselines")
        pooled = self.table("max_pooled.json", of="6g-function-text-baselines")
        auc = scanner.one(dataset="primevul", slice="pooled")["auc"]
        char = Point.of(auc) if self.scanner_whisker else Point(auc["value"], None, None)
        bars = {p: [Point.of(probe.one(model=key, prompt=p)["auc"]) for key in self.models]
                for p in ("primed", "neutral")}
        bars["verbalized"] = [Point.of(answer.one(model=key, prompt="primed")["answer_auc"])
                              for key in self.models]
        bars["char"] = [char] * len(self.models)
        lines = {"token bag": {}, "max-pooled": {}}
        for tokenizer in ("qwen", "gemma"):
            row = dict(dataset="primevul", tokenizer=tokenizer)
            lines["token bag"][tokenizer] = bag.one(tokens="all", weighting="tfidf", **row)["auc"]["value"]
            best = pooled.one(scanner=self.max_pooled_scanner, C_chosen_by="token validation AUC", **row)
            lines["max-pooled"][tokenizer] = best["auc"]["value"]
        return {"models": [MODELS[key].label for key in self.models],
                "bars": bars, "char": char.value, "lines": lines}

    def draw(self, values, theme):
        hue = [theme.hue(MODELS[key]) for key in self.models]
        tint = [theme.tint(MODELS[key]) for key in self.models]
        x, w = np.arange(len(self.models)), 0.2
        fig, ax = self.canvas(self.size)
        styles = ((hue, hue, None, -1.5), (tint, hue, None, -0.5), (hue, tint, r"\\\\", 0.5),
                  (theme.bargray, theme.muted, None, 1.5))
        for (name, points), (face, edge, hatch, mul) in zip(values["bars"].items(), styles):
            at = x + mul * w
            ax.bar(at, [p.value for p in points], w, color=face, edgecolor=edge,
                   lw=0.6, hatch=hatch, zorder=2)
            if name != "char" or self.scanner_whisker:
                whiskers(ax, at, points, theme, linewidth=0.7, cap=1.5, alpha=0.55)
            if name != "char":
                for i, p in enumerate(points):
                    ax.text(at[i], p.high + 0.002, f"{p.value:.3f}", ha="center", va="bottom",
                            fontsize=5.5, color=hue[i])
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        char = values["char"]
        label = dict(transform=trans, ha="left", va="center", fontsize=6.6)
        ax.axhline(char, color=theme.muted, lw=1.3, ls="--", zorder=1)
        ax.text(1.008, char, f"char ceiling\n{char:.3f}", color=theme.muted, **label)
        ax.axhline(0.5, color=theme.faint, lw=0.8, ls="--", zorder=1)
        ax.text(1.008, 0.5, "chance", color=theme.faint, **label)
        ax.set_xticks(x, values["models"], fontsize=8)
        for tick, colour in zip(ax.get_xticklabels(), hue):
            tick.set_color(colour)
        ax.set_xlim(-0.55, len(x) - 0.45)
        self._baseline_lines(ax, trans, values["lines"], theme)
        ax.set_ylabel("example-level test AUC", fontsize=8)
        ax.set_ylim(*self.y_limits)
        ax.set_yticks(np.arange(0.46, 0.641, 0.02))
        ax.yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
        ax.tick_params(axis="y", labelsize=8)
        grid(ax, theme, "y")
        handles = [(theme.accent, theme.accent, None), (theme.light, theme.accent, None),
                   (theme.accent, theme.light, r"\\\\"), (theme.bargray, theme.muted, None)]
        fig.legend(handles=[Patch(facecolor=f, edgecolor=e, lw=0.6, hatch=h, label=label)
                            for (f, e, h), label in zip(handles, self.legend)],
                   fontsize=6.6, frameon=False, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.93),
                   handlelength=1.6, columnspacing=1.6)
        fig.suptitle(self.title, fontsize=11, fontweight="bold", y=0.995)
        fig.subplots_adjust(left=0.085, right=0.88, top=0.83, bottom=0.09)
        return fig

    def _baseline_lines(self, ax, trans, lines, theme):
        families = [MODELS[key].tokenizer_family for key in self.models]
        nq = families.count("qwen")
        if families != ["qwen"] * nq + ["gemma"] * (len(families) - nq):
            raise ValueError("the baseline segments require the Qwen models together before the Gemma models")
        xlo, xhi = ax.get_xlim()
        split = (nq - 0.5 - xlo) / (xhi - xlo)
        styles = ((1.0, (0, (7.0, 1.6, 1.2, 1.6))), (1.1, (0, (0.9, 1.5))))
        for (name, label), (lw, ls) in zip(self.line_labels.items(), styles):
            for tokenizer, start, end in (("qwen", 0.0, split), ("gemma", split, 1.0)):
                ax.axhline(lines[name][tokenizer], xmin=start, xmax=end, color=theme.muted,
                           lw=lw, ls=ls, zorder=1)
            ax.text(1.008, lines[name]["gemma"] + 0.0034, label, transform=trans, ha="left", va="top",
                    fontsize=6.6, color=theme.muted)
