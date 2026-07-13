"""Stable per-baseline colors for benchmark figures.

Colors come from the ported alphapepttools qualitative palette
(:func:`alphanovo.utils.figures.colors.BasePalettes.get`); the baseline-to-palette
index assignment is configured in ``baselines.yaml`` so a baseline reads as the
same color across figures.
"""

from pathlib import Path

import yaml

from alphanovo.utils.figures.colors import BasePalettes

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


def _load_baseline_colors() -> dict[str, tuple]:
    palette = BasePalettes.get("qualitative", n=9)
    indices = yaml.safe_load(_CONFIG_PATH.read_text())
    return {name: palette[index] for name, index in indices.items()}


BASELINE_COLORS: dict[str, tuple] = _load_baseline_colors()
