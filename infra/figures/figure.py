"""Drawing the post's light and dark images from the tables of their experiments."""
import inspect
from pathlib import Path

import matplotlib
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure as MatplotlibFigure

from infra import Table, paths
from infra.experiment import load_module
from infra.figures.style import THEMES, Theme, register_fonts, rescale_text, save, text_scale


class Figure:
    """One image of the post. values() selects what it shows from result tables and draw() draws it.
    The class attributes say what decides which models, series and slices appear."""

    image: str
    post: str
    also_reads = ()
    font_family = ("sans-serif",)

    def __init__(self, folder: Path | None = None):
        self.experiment = Path(inspect.getfile(type(self))).resolve().parent.name
        self.folder = folder if folder is not None else paths.figures(self.experiment)

    def table(self, file: str, of: str | None = None) -> Table:
        """Load an own result table or one from a named experiment in also_reads."""
        if of is not None and of not in self.also_reads:
            raise LookupError(f"{self.image} does not declare {of} in also_reads")
        return Table.load(paths.experiment(of or self.experiment) / "results" / file)

    def values(self) -> dict:
        """The categories, estimates and counts the image shows, in plotting order."""
        raise NotImplementedError

    def draw(self, values: dict, theme: Theme) -> MatplotlibFigure:
        """Draw the supplied values in one theme."""
        raise NotImplementedError

    def canvas(self, size, rows=1, columns=1, **subplots):
        """A new figure of size (width, height) inches on an Agg canvas, and its axes."""
        fig = MatplotlibFigure(figsize=size)
        FigureCanvasAgg(fig)
        return fig, fig.subplots(rows, columns, **subplots)

    def render(self) -> list[Path]:
        """Read the values once and write the light and dark images, in that order."""
        register_fonts()
        values = self.values()
        self.folder.mkdir(parents=True, exist_ok=True)
        written = []
        for theme in THEMES:
            rc = {**matplotlib.rcParamsDefault, **theme.rc(), "font.family": self.font_family}
            rc.pop("backend")  # the canvas is Agg regardless of the application's backend
            with matplotlib.rc_context(rc):
                fig = self.draw(values, theme)
                rescale_text(fig, text_scale(fig.get_size_inches()[0]))
                path = self.folder / f"{self.image}{theme.suffix}.png"
                save(fig, path, theme)
                written.append(path)
        return written


def load_figures(experiment: str) -> list[type[Figure]]:
    """The Figure classes defined in an experiment's figure.py, in definition order."""
    module = load_module(paths.experiment(experiment) / "figure.py", f"{experiment}.figure")
    return [value for value in vars(module).values()
            if isinstance(value, type) and issubclass(value, Figure) and value.__module__ == module.__name__]
