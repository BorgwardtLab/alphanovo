"""Stable per-baseline colors for every figure in the repository.

``baselines.yaml`` is the single registry; this module resolves it. Import :func:`baseline_color` or
:func:`baseline_hex` rather than writing a hex code into a plotting script, so a model reads as the
same colour in the species benchmark panels, the HLA panels and the standalone ``figures/`` scripts.

Lookup is case- and separator-insensitive, because the two figure families spell the same model
differently: the benchmark side says ``Casanovo``/``ModaNovo``/``RNoVA`` and the HLA side says
``CasaNovo``/``Modanovo``/``RNovA``. Normalizing here means neither family has to change its own
labels to share a palette. ``InstaNovo`` and ``InstaNovo+`` stay distinct: ``+`` survives
normalization.
"""

from pathlib import Path

import yaml
from matplotlib.colors import to_rgba

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


def _normalize(name: str) -> str:
    """Fold a model name to its lookup key: case-insensitive, ignoring spaces and hyphens."""
    return name.casefold().replace("-", "").replace(" ", "").replace("_", "")


def _load_baseline_colors() -> dict[str, tuple]:
    colors = yaml.safe_load(_CONFIG_PATH.read_text())
    resolved: dict[str, tuple] = {}
    for name, color in colors.items():
        rgba = to_rgba(color)
        # Both spellings are registered so existing exact-name lookups (BASELINE_COLORS["Casanovo"])
        # and normalized ones keep working against one dict.
        resolved[name] = rgba
        resolved[_normalize(name)] = rgba
    return resolved


#: Registry keyed by canonical name AND normalized name. Prefer :func:`baseline_color`.
BASELINE_COLORS: dict[str, tuple] = _load_baseline_colors()

#: Canonical spellings only, in registry order — the authoritative model list.
CANONICAL_NAMES: tuple[str, ...] = tuple(yaml.safe_load(_CONFIG_PATH.read_text()))


def baseline_color(name: str) -> tuple:
    """RGBA for one model, matched case- and separator-insensitively.

    Parameters
    ----------
    name : str
        Model name in any registered spelling, e.g. ``"CasaNovo"`` or ``"Casanovo"``.

    Returns
    -------
    tuple
        RGBA 4-tuple.

    Raises
    ------
    KeyError
        If the model is not registered. Unregistered models raise rather than falling back to a
        default colour, because a silently grey series in a finished panel reads as a real result.

    Example
    -------
    >>> from alphanovo.utils.figures.baselines import baseline_color
    >>> baseline_color("CasaNovo") == baseline_color("Casanovo")
    True
    """
    key = _normalize(name)
    if key not in BASELINE_COLORS:
        raise KeyError(f"no registered colour for model {name!r}; add it to baselines.yaml")
    return BASELINE_COLORS[key]


def baseline_hex(name: str) -> str:
    """Hex string for one model, for callers that need ``#RRGGBB`` rather than RGBA.

    Parameters
    ----------
    name : str
        Model name in any registered spelling.

    Returns
    -------
    str
        Lowercase ``#rrggbb``.

    Example
    -------
    >>> from alphanovo.utils.figures.baselines import baseline_hex
    >>> baseline_hex("AlphaNovo")
    '#4477aa'
    """
    red, green, blue, _ = baseline_color(name)
    return f"#{round(red * 255):02x}{round(green * 255):02x}{round(blue * 255):02x}"
