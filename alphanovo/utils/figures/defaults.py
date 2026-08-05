"""Central plot-aesthetics configuration.

Ported from MannLabs ``alphapepttools`` ``pl/defaults.py``:
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/defaults.py

Sizes follow *Nature*'s artwork requirements
(https://www.nature.com/nature/for-authors/final-submission):

- Figures are 89 mm (single column), 120-136 mm (column-and-a-half) or 183 mm
  (double column) wide. A figure stays under 170 mm tall so its legend fits on
  the same page; the absolute page depth is 247 mm.
- Panel labels are 8 pt bold upright; all other text is at most 7 pt and never
  below 5 pt.
- Line weights stay between 0.25 pt and 1 pt at final size, because strokes
  thinner than 0.25 pt can disappear in print.
- Raster output is 300-600 dpi.

:data:`PlotSettings.preset_sizes` carries both vocabularies. The three named
widths are Nature's published measures, for figures authored at final width.
The fractional keys are fractions of the double-column measure, for panels
sized relative to the page and for the height slot of a ``figsize`` pair, which
Nature does not standardise.
"""

import matplotlib.colors as mpl_colors

NATURE_WIDTHS_MM = {"single": 89.0, "one_and_half": 136.0, "double": 183.0}
NATURE_MAX_FIGURE_HEIGHT_MM = 170.0
NATURE_PAGE_DEPTH_MM = 247.0
NATURE_MIN_LINEWIDTH_PT = 0.25
NATURE_MAX_LINEWIDTH_PT = 1.0
NATURE_MIN_FONT_PT = 5
NATURE_MAX_FONT_PT = 7
_FRACTIONAL_WIDTHS_MM = {
    fraction: NATURE_WIDTHS_MM["double"] * float(fraction) for fraction in ("1", "0.75", "0.5", "0.25")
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
        # Nature labels multi-part panels with 8 pt bold upright letters, which
        # is the one element allowed above the 7 pt ceiling.
        self.panel_label = {"size": 8, "weight": "bold", "style": "normal"}
        self.marker_sizes = {"small": 5, "medium": 10, "large": 15}
        self.linewidths = {"small": 0.25, "medium": 0.33, "large": 0.83}
        self.highlight_colors = {"high": "#9ecae1", "low": "#fdae6b", "general": "#5ec962"}
        self.resolution = {"dpi": 300}
        self.preset_sizes = {**NATURE_WIDTHS_MM, **_FRACTIONAL_WIDTHS_MM}
        self.page_depth_mm = NATURE_PAGE_DEPTH_MM
        self.max_figure_height_mm = NATURE_MAX_FIGURE_HEIGHT_MM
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
