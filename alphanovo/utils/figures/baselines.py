"""Stable per-baseline colors and markers for benchmark figures.

The baseline-to-color assignment is configured in ``baselines.yaml`` so a
baseline reads as the same color across figures. Markers give each baseline
the same glyph wherever figures draw points.
"""

from pathlib import Path

import yaml
from matplotlib.colors import to_rgba

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


def _load_baseline_colors() -> dict[str, tuple]:
    colors = yaml.safe_load(_CONFIG_PATH.read_text())
    return {name: to_rgba(color) for name, color in colors.items()}


BASELINE_COLORS: dict[str, tuple] = _load_baseline_colors()

BASELINE_MARKERS: dict[str, str] = {
    "AlphaNovo": "o",
    "InstaNovo": "s",
    "InstaNovo+": "^",
    "Casanovo": "D",
    "ModaNovo": "P",
    "PiPrimeNovo": "X",
    "RNoVA": "*",
    "AdaNovo": "v",
    "ContraNovo": "<",
    "RefineNovo": ">",
    "PiHelixNovo": "p",
    "PiHelixNovo2": "h",
    "InstaNovo-P": "d",
    "PrimeNovo-PTM": "8",
    "XuanjiNovo": "x",
}
assert BASELINE_MARKERS.keys() <= BASELINE_COLORS.keys()
assert len(set(BASELINE_MARKERS.values())) == len(BASELINE_MARKERS)
