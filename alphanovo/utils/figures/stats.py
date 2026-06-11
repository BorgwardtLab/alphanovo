"""Statistical annotation helpers for figures (significance stars, p-value labels)."""

from __future__ import annotations


def significance_stars(p_value: float) -> str:
    """Return GraphPad-style significance notation for a p-value.

    Parameters
    ----------
    p_value : float
        Two-sided p-value.

    Returns
    -------
    str
        ``****`` (<1e-4), ``***`` (<1e-3), ``**`` (<1e-2), ``*`` (<5e-2), else ``n.s.``.

    Example
    -------
    >>> from alphanovo.utils.figures.stats import significance_stars
    >>> significance_stars(0.012)
    '*'
    >>> significance_stars(0.3)
    'n.s.'
    """
    if p_value < 1e-4:
        return "****"
    if p_value < 1e-3:
        return "***"
    if p_value < 1e-2:
        return "**"
    if p_value < 5e-2:
        return "*"
    return "n.s."


def format_p_value(p_value: float) -> str:
    """Return a compact p-value label with a trailing significance marker.

    Parameters
    ----------
    p_value : float
        Two-sided p-value.

    Returns
    -------
    str
        ``p = <value> <stars>`` with fixed-point notation at or above 1e-3 and scientific
        notation below it.

    Example
    -------
    >>> from alphanovo.utils.figures.stats import format_p_value
    >>> format_p_value(0.012)
    'p = 0.012 *'
    """
    if p_value >= 0.001:
        base = f"p = {p_value:.3f}"
    else:
        base = f"p = {p_value:.1e}".replace("e-0", "e-").replace("e+0", "e+")
    return f"{base} {significance_stars(p_value)}"
