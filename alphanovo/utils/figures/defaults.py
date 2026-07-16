"""Central plot-aesthetics configuration.

Ported verbatim from MannLabs ``alphapepttools`` ``pl/defaults.py``:
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/defaults.py

Font sizes and line widths follow AlphaPeptTools. Figure-size presets are
fractions of the active Springer Nature template's 372 pt text width.
"""

import matplotlib.colors as mpl_colors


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
        self.marker_sizes = {"small": 5, "medium": 10, "large": 15}
        self.linewidths = {"small": 0.17, "medium": 0.33, "large": 0.83}
        self.highlight_colors = {"high": "#9ecae1", "low": "#fdae6b", "general": "#5ec962"}
        self.resolution = {"dpi": 300}
        full_width_mm = 372 * 25.4 / 72.27
        self.preset_sizes = {
            "1": full_width_mm,
            "0.75": full_width_mm * 0.75,
            "0.5": full_width_mm * 0.5,
            "0.25": full_width_mm * 0.25,
        }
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
