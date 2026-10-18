"""Tick- and bar-label formatters shared by the manuscript figure family."""

import numpy as np


def compact_count(value: float, _position: int | None = None) -> str:
    """Format a count with ``k`` or ``M`` suffixes and up to three significant figures.

    Accepts the tick-position argument passed by ``matplotlib.ticker.FuncFormatter``.

    Parameters
    ----------
    value : float
        Count to label. Negative counts keep their sign.
    _position : int, optional
        Tick index supplied by :class:`matplotlib.ticker.FuncFormatter`. Unused.

    Returns
    -------
    str
        Rounded count, using ``k`` for thousands and ``M`` for millions.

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
