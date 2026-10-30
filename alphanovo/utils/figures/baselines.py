"""Stable model colours keyed by canonical model name."""

from pathlib import Path

import yaml
from matplotlib.colors import to_rgba

_CONFIG_PATH = Path(__file__).parent / "baselines.yaml"


BASELINE_COLORS: dict[str, tuple] = {
    name: to_rgba(color) for name, color in yaml.safe_load(_CONFIG_PATH.read_text()).items()
}
