"""The palettes, typography and tight PNG crop of the published figures."""
import colorsys
from dataclasses import dataclass
from pathlib import Path

from matplotlib import font_manager, patheffects

from infra import Model, paths


@dataclass(frozen=True)
class Theme:
    """The colours of one version of an image and how its file is named."""

    name: str
    suffix: str
    page: str
    background: str
    ink: str
    accent: str
    brick: str
    green: str
    gray: str
    light: str
    brick_light: str
    muted: str
    faint: str
    ebar: str
    grid: str
    bargray: str
    sep: str

    def hue(self, model: Model) -> str:
        """Brick for a Qwen model, accent for a Gemma model."""
        return self.brick if model.tokenizer_family == "qwen" else self.accent

    def tint(self, model: Model) -> str:
        """The light version of this model's hue."""
        return self.brick_light if model.tokenizer_family == "qwen" else self.light

    def rc(self) -> dict:
        """Matplotlib settings for text, axes and background in this theme."""
        return {"font.sans-serif": _sans_serif_stack(),
                "axes.unicode_minus": False,
                "text.color": self.ink, "axes.labelcolor": self.ink, "axes.titlecolor": self.ink,
                "axes.edgecolor": self.ink, "xtick.color": self.ink, "ytick.color": self.ink,
                "figure.facecolor": self.background, "axes.facecolor": self.background,
                "savefig.facecolor": self.background}


LIGHT = Theme("light", "", "white", "white", ink="#1a1a1a", accent="#2f4b7c", brick="#d55e00",
              green="#2f7d50", gray="#9aa3af", light="#cdd5e3", brick_light="#f4cdb4", muted="#555555",
              faint="#6e6e6e", ebar="#333333", grid="#e3e7ee", bargray="#bbbbbb", sep="#dadfe8")
DARK = Theme("dark", "-dark", "#0b0b0b", "none", ink="#f2f2f2", accent="#6f97ff", brick="#e8552e",
             green="#5fb887", gray="#9aa3af", light="#9fb0cc", brick_light="#e0a48a", muted="#c9c9c9",
             faint="#9c9c9c", ebar="#cfcfcf", grid="#30353f", bargray="#6a6a6a", sep="#2a2f3a")
THEMES = (LIGHT, DARK)


def _sans_serif_stack() -> list[str]:
    """Use Inter when installed (system or store/fonts/), else cleanly fall back to matplotlib sans-serif."""
    installed = {entry.name for entry in font_manager.fontManager.ttflist}
    fallback = ["DejaVu Sans", "Helvetica", "Arial"]
    return ["Inter", *fallback] if "Inter" in installed else fallback


def register_fonts() -> None:
    """Register local Inter font files if installed under store/fonts/; otherwise fall back cleanly to
    system Inter or matplotlib's default sans-serif font."""
    font_dir = paths.STORE / "fonts"
    if not font_dir.is_dir():
        return
    manager = font_manager.fontManager
    registered = {entry.fname for entry in manager.ttflist}
    for file in sorted(font_dir.glob("Inter*.ttf")):
        if str(file) not in registered:
            manager.addfont(file)


def text_scale(width: float) -> float:
    """Text enlargement for a figure of this width in inches when displayed in the post."""
    return min(1.4, 1.12 * width / 7.2)


def rescale_text(fig, scale: float) -> None:
    """Scale figure texts and the labels, ticks, annotations and local legend of each axes."""
    texts = list(fig.texts)
    for ax in fig.get_axes():
        texts += [ax.title, ax.xaxis.label, ax.yaxis.label]
        texts += ax.get_xticklabels() + ax.get_yticklabels() + list(ax.texts)
        legend = ax.get_legend()
        if legend is not None:
            texts += list(legend.get_texts())
            title = legend.get_title()
            if title is not None and title.get_text():
                texts.append(title)
    for text in texts:
        text.set_fontsize(text.get_fontsize() * scale)


def keep_in_crop(fig, *artists) -> None:
    """Keep these artists outside the axes in the tight crop."""
    fig._bbox_extra = [*getattr(fig, "_bbox_extra", []), *artists]


def save(fig, path: Path, theme: Theme) -> None:
    """Write a tight 200-dpi PNG, transparent in the dark theme."""
    fig.savefig(path, dpi=200, transparent=theme.name == "dark", bbox_inches="tight",
                pad_inches=0.04, bbox_extra_artists=getattr(fig, "_bbox_extra", None))


def grid(ax, theme: Theme, axis: str) -> None:
    """Hide the top and right spines and place a thin grid behind the data on x, y or both."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis=axis, lw=0.4, color=theme.grid, zorder=0)
    ax.set_axisbelow(True)


def outline(artists, theme: Theme, *, width: float, alpha: float | None = None) -> None:
    """Stroke in the page colour behind each artist to separate touching whiskers, labels and bars."""
    stroke = dict(linewidth=width, foreground=theme.page)
    if alpha is not None:
        stroke["alpha"] = alpha
    for artist in artists:
        artist.set_path_effects([patheffects.withStroke(**stroke)])


def desaturated(colour: str, scale: float) -> str:
    """Scale the HLS saturation of a hex colour, preserving hue and lightness."""
    hex_rgb = colour.lstrip("#")
    rgb = [int(hex_rgb[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    hue, lightness, saturation = colorsys.rgb_to_hls(*rgb)
    rgb = colorsys.hls_to_rgb(hue, lightness, saturation * scale)
    return "#%02x%02x%02x" % tuple(round(c * 255) for c in rgb)


def darkened(colour: str, factor: float = 0.78) -> str:
    """Multiply the RGB channels of a hex colour toward black."""
    hex_rgb = colour.lstrip("#")
    return "#%02x%02x%02x" % tuple(int(int(hex_rgb[i:i + 2], 16) * factor) for i in (0, 2, 4))
