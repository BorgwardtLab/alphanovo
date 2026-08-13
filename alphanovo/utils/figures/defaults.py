"""Central plot-aesthetics configuration.

Ported from MannLabs ``alphapepttools`` ``pl/defaults.py``:
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/defaults.py

Sizes follow the manuscript artwork requirements
(https://www.nature.com/nature/for-authors/final-submission). See the
``Figures`` section of ``AGENTS.md`` for the full band list and the policy for
using these settings when authoring a panel; the exact values are the
constants below.

``preset_sizes`` holds both the named widths above and fractions of the
double-column measure, the latter for the height slot of a ``figsize`` pair,
which the guidelines do not standardise. The ladder used to stop at ``0.5``
and ``0.25`` with nothing between 91.5 mm and 45.7 mm; the intermediate
fractions (``0.4``, ``0.33``, ``0.2``, ``0.15``) fill the range a small inset,
a two-series slope, or a short text table actually wants.

``0.125`` is the ladder's floor, and it is measured, not a round number. Axis
furniture does not shrink below 5 pt, so it costs a fixed ~17 mm whatever the
canvas: a labelled panel keeps 64.7% of its area for data at ``0.4``, 47.2% at
``0.25``, 13.6% at ``0.125`` and 4.0% at ``0.1``. Past that ``tight_layout``
stops coping and returns an axes WIDER than the figure -- 10.6 mm of axes in a
13.7 mm canvas at ``0.075`` -- silently, with no exception. Do not add a
smaller rung for a panel carrying ticks or axis labels. Artifacts with no axis
furniture (swatches, sparklines, legend strips) size themselves from their
content.
"""

import matplotlib.colors as mpl_colors

COLUMN_WIDTHS_MM = {"single": 89.0, "one_and_half": 136.0, "double": 183.0}
MAX_FIGURE_HEIGHT_MM = 170.0
PAGE_DEPTH_MM = 247.0
MIN_LINEWIDTH_PT = 0.25
MAX_LINEWIDTH_PT = 1.0
MIN_FONT_PT = 5
MAX_FONT_PT = 7
# Ratios, not millimetres, so the ladder tracks any change to the double-column measure.
_FRACTIONAL_WIDTHS_MM = {
    fraction: COLUMN_WIDTHS_MM["double"] * float(fraction)
    for fraction in ("1", "0.75", "0.5", "0.4", "0.33", "0.25", "0.2", "0.15", "0.125")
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
