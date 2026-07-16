"""Stable per-baseline colors for benchmark figures.

The baseline-to-color assignment is configured in ``baselines.yaml`` so a
baseline reads as the same color across figures.
"""

from pathlib import Path

import yaml
from matplotlib.colors import to_rgba

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


def _load_baseline_colors() -> dict[str, tuple]:
    colors = yaml.safe_load(_CONFIG_PATH.read_text())
    return {name: to_rgba(color) for name, color in colors.items()}


BASELINE_COLORS: dict[str, tuple] = _load_baseline_colors()
