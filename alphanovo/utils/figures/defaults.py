"""Central plot-aesthetics configuration.

Ported from MannLabs ``alphapepttools`` ``pl/defaults.py``:
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/defaults.py

Sizes follow the manuscript artwork requirements:
https://www.nature.com/nature/for-authors/final-submission
See the ``Figures`` section of ``AGENTS.md`` for authoring policy.

``preset_sizes`` combines named journal widths with fractions of the
double-column width. Do not add fractions below ``0.125`` for panels with ticks
or axis labels: fixed 5 pt axis furniture can make ``tight_layout`` return axes
wider than the figure.
"""

import matplotlib.colors as mpl_colors

COLUMN_WIDTHS_MM = {"single": 89.0, "one_and_half": 136.0, "double": 183.0}
MAX_FIGURE_HEIGHT_MM = 170.0
PAGE_DEPTH_MM = 247.0
MIN_LINEWIDTH_PT = 0.25
MAX_LINEWIDTH_PT = 1.0
MIN_FONT_PT = 5
MAX_FONT_PT = 7
_FRACTIONAL_WIDTHS_MM = {
    fraction: COLUMN_WIDTHS_MM["double"] * float(fraction)
    for fraction in (
        "1",
        "0.75",
        "0.6",
        "0.5",
        "0.45",
        "0.4",
        "0.33",
        "0.3125",
        "0.3",
        "0.275",
        "0.25",
        "0.2",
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
        self.axes = {"title_size": 7, "label_size": 6, "tick_size": 6}
        self.legend = {"font_size": 6, "title_size": 6}
        # The one element allowed above the 7 pt ceiling.
        self.panel_label = {"size": 8, "weight": "bold", "style": "normal"}
        self.marker_sizes = {"small": 5, "medium": 10, "large": 15}
        self.linewidths = {"small": 0.25, "medium": 0.33, "large": 0.83}
        self.highlight_colors = {"high": "#9ecae1", "low": "#fdae6b", "general": "#5ec962"}
        self.resolution = {"dpi": 300}
        self.preset_sizes = {**COLUMN_WIDTHS_MM, **_FRACTIONAL_WIDTHS_MM}
        self.page_depth_mm = PAGE_DEPTH_MM
        self.max_figure_height_mm = MAX_FIGURE_HEIGHT_MM
        self.na_identifiers = ["nan"]
        self.na_color = mpl_colors.to_rgba("lightgrey")

    def to_dict(self) -> dict:
        """Return all public settings as a dictionary.

        Returns
        -------
        dict
            The configuration mapping (font sizes, axes, linewidths, etc.).
        """
        return {key: value for key, value in self.__dict__.items() if not key.startswith("__")}


plot_settings = PlotSettings()
