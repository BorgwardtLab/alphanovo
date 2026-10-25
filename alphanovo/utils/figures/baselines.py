"""Stable model colours keyed by canonical model name."""

from collections.abc import Iterable
from pathlib import Path

import yaml
from matplotlib.colors import to_rgba

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


BASELINE_COLORS: dict[str, tuple] = {
    name: to_rgba(color) for name, color in yaml.safe_load(_CONFIG_PATH.read_text()).items()
}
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
