"""Stable per-baseline colors for every figure in the repository.

``baselines.yaml`` is the single registry; this module resolves it. Import :func:`baseline_color` or
:func:`baseline_hex` rather than writing a hex code into a plotting script, so a model reads as the
same colour in the species benchmark panels, the HLA panels and the standalone ``figures/`` scripts.

Lookups require the canonical model names declared in the registry.
"""

from collections.abc import Iterable
from pathlib import Path

import yaml
from matplotlib.colors import to_rgba

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


def _load_baseline_colors() -> dict[str, tuple]:
    colors = yaml.safe_load(_CONFIG_PATH.read_text())
    return {name: to_rgba(color) for name, color in colors.items()}


#: Registry keyed by canonical model name. Prefer :func:`baseline_color`.
BASELINE_COLORS: dict[str, tuple] = _load_baseline_colors()

#: Canonical spellings only, in registry order — the authoritative model list.
CANONICAL_NAMES: tuple[str, ...] = tuple(BASELINE_COLORS)


def validate_model_names(names: Iterable[str]) -> None:
    """Require registered model identities at scoring and figure input boundaries.

    Parameters
    ----------
    names : collections.abc.Iterable[str]
        Configured model identities, without filename or display-label aliases.

    Raises
    ------
    ValueError
        If any identity is empty, non-string or absent from the model registry.
    """
    names_selected = list(names)
    if any(not isinstance(name, str) or not name for name in names_selected):
        raise ValueError("model names must be nonempty strings")
    names_unknown = set(names_selected) - set(CANONICAL_NAMES)
    if names_unknown:
        raise ValueError(f"unregistered model names: {sorted(names_unknown)}; use canonical model names")


def baseline_color(name: str) -> tuple:
    """Return the registered RGBA value for one canonical model name.

    Parameters
    ----------
    name : str
        Canonical model name, such as ``"Casanovo"``.

    Returns
    -------
    tuple
        RGBA 4-tuple.

    Raises
    ------
    KeyError
        If the model name is not registered.

    Example
    -------
    >>> from alphanovo.utils.figures.baselines import baseline_color
    >>> len(baseline_color("Casanovo"))
    4
    """
    if name not in BASELINE_COLORS:
        raise KeyError(f"no registered colour for model {name!r}; add it to baselines.yaml")
    return BASELINE_COLORS[name]


def baseline_hex(name: str) -> str:
    """Return the registered model color as a hex string.

    Parameters
    ----------
    name : str
        Canonical model name from ``baselines.yaml``.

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
