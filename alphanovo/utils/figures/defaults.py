"""Central plot-aesthetics configuration.

``PlotSettings`` is adapted from MannLabs ``alphapepttools`` with local size and stroke limits:
https://github.com/MannLabs/alphapepttools/blob/66ee3072bdaa4dc3d70b119d713a2dc22b275043/src/alphapepttools/pl/defaults.py#L83-L178

See the shared publication figure guidelines linked from ``AGENTS.md`` for
article-type widths and caption-dependent artwork heights. Heights must be
selected explicitly for each canvas.

``preset_sizes`` combines named journal widths with fractions of the
double-column width. Do not add fractions below ``0.125`` for panels with ticks
or axis labels: fixed 5 pt axis furniture can make ``tight_layout`` return axes
wider than the figure.
"""

from alphanovo.utils.figures.colors import HIGHLIGHT_COLORS, NA_COLOR

COLUMN_WIDTHS_MM = {"single": 88.0, "double": 180.0}
MIN_LINEWIDTH_PT = 0.25
MAX_LINEWIDTH_PT = 1.0
MIN_FONT_PT = 5
MAX_FONT_PT = 7
MAX_FIGURE_HEIGHT_MM = 170
_FRACTIONAL_WIDTHS_MM = {
    fraction: COLUMN_WIDTHS_MM["double"] * float(fraction)
    for fraction in (
        "1",
        "0.75",
        "0.725",
        "0.7",
        "0.625",
        "0.6",
        "0.5",
        "0.45",
        "0.425",
        "0.4",
        "0.33",
        "0.3125",
        "0.3",
        "0.275",
        "0.25",
        "0.2",
        "0.19",
        "0.175",
        "0.15",
        "0.125",
    )
}


class PlotSettings:
    """Default font sizes, line widths, resolution, and figure-size presets.

    A module-level :data:`plot_settings` instance is created on import and used
    as the default configuration throughout the figure toolkit.

    Example
    -------
    >>> from alphanovo.utils.figures.defaults import plot_settings
    >>> plot_settings.font_sizes["large"]
    7
    """

    def __init__(self):
        self.font_sizes = {"small": 5, "medium": 6, "large": 7}
        self.axes = {
            "title_size": 6,
            "label_size": 6,
            "tick_size": 6,
            "title_pad": 3,
            "label_pad": 2,
            "linewidth": 0.33,
            "spines_top": False,
            "spines_right": False,
            "grid": False,
        }
        self.ticks = {
            "direction": "out",
            "major": {"size": 2, "pad": 2, "width": 0.25},
            "minor": {"size": 1, "pad": 2, "width": 0.25},
        }
        self.annotation = {"font_size": 6}
        self.legend = {
            "font_size": 6,
            "title_size": 6,
            "frameon": False,
            "handlelength": 1.2,
            "handletextpad": 0.4,
            "columnspacing": 0.8,
            "labelspacing": 0.5,
            "borderpad": 0,
            "borderaxespad": 0,
            "compact": {"handlelength": 0.7, "handletextpad": 0.3, "columnspacing": 0.5, "labelspacing": 0.3},
        }
        self.panel_label = {"size": 7, "weight": "bold", "style": "normal"}
        # Scatter marker areas are measured in square typographic points.
        self.marker_areas = {"small": 5, "medium": 10, "large": 15}
        self.linewidths = {"small": 0.25, "medium": 0.33, "large": 0.83, "emphasis": 1.0}
        self.highlight_colors = HIGHLIGHT_COLORS.copy()
        self.export = {"dpi": 300, "bbox_inches": None, "pdf_fonttype": 42, "ps_fonttype": 42, "svg_fonttype": "none"}
        self.resolution = {"dpi": 300}
        self.preset_sizes = {**COLUMN_WIDTHS_MM, **_FRACTIONAL_WIDTHS_MM}
        self.max_figure_height_mm = MAX_FIGURE_HEIGHT_MM
        self.na_identifiers = ["nan"]
        self.na_color = NA_COLOR

    def to_dict(self) -> dict:
        """Return all public settings as a dictionary.

        Returns
        -------
        dict
            The configuration mapping (font sizes, axes, linewidths, etc.).
        """
        return {key: value for key, value in self.__dict__.items() if not key.startswith("__")}


plot_settings = PlotSettings()
