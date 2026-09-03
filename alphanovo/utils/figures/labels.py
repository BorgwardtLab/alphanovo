"""Tick- and bar-label formatters shared by the manuscript figure family."""

import numpy as np


def compact_count(value: float, _position: int | None = None) -> str:
    """Format a count as a short decade-suffixed label.

    Three significant figures inside every decade, so a bar label and the tick
    label on the axis behind it round the same way. The two-argument signature is
    :class:`matplotlib.ticker.FuncFormatter`-compatible: matplotlib passes the tick
    index second, and a label does not depend on it.

    Parameters
    ----------
    value : float
        Count to label. Negative counts keep their sign.
    _position : int, optional
        Tick index supplied by :class:`matplotlib.ticker.FuncFormatter`. Unused.

    Returns
    -------
    str
        The count with a ``k`` or ``M`` suffix once it reaches that decade.

    Example
    -------
    >>> from alphanovo.utils.figures.labels import compact_count
    >>> [compact_count(count) for count in (0, 812, 1234, 27519, 183530, 2_500_000)]
    ['0', '812', '1.23k', '27.5k', '184k', '2.5M']
    """
    if np.isclose(value, 0.0):
        return "0"
    if abs(value) >= 1_000_000:
        return f"{value / 1_000_000:.3g}M"
    if abs(value) >= 1_000:
        return f"{value / 1_000:.3g}k"
    return f"{value:g}"
