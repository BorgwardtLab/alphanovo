"""Central plot-aesthetics configuration.

Ported verbatim from MannLabs ``alphapepttools`` ``pl/defaults.py``:
https://github.com/MannLabs/alphapepttools/blob/main/src/alphapepttools/pl/defaults.py

Font sizes, line widths, and journal-column figure-width presets are tuned for
physically small publication panels (mm-based widths, 5/6/7 pt fonts).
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
        self.preset_sizes = {
            "3": 283,
            "2.5": 227,
            "2": 183,
            "1.5": 135,
            "1": 89,
            "0.5": 45,
            "0.25": 22.5,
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
