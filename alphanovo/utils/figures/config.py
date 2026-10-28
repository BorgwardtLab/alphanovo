"""Load figure inputs and settings without implicit configuration fallbacks."""

from pathlib import Path

from matplotlib.colors import to_hex
from omegaconf import OmegaConf

from alphanovo.utils.figures.baselines import BASELINE_COLORS


def load_config(path: Path) -> dict:
    """Resolve interpolation and paths relative to the configuration file.

    Parameters
    ----------
    path : Path
        YAML configuration with explicit inputs, outputs and scientific settings.

    Returns
    -------
    dict
        Resolved configuration; input and output paths are absolute ``Path`` objects.
    """
    config = OmegaConf.to_container(OmegaConf.load(path), resolve=True, throw_on_missing=True)
    if not isinstance(config, dict):
        raise TypeError(f"Figure configuration must be a mapping: {path}")
    directory = path.resolve().parent
    for section in config.values():
        if not isinstance(section, dict):
            continue
        for name in ("inputs", "outputs"):
            for key, value in section[name].items():
                if isinstance(value, list):
                    section[name][key] = [(directory / item).resolve() for item in value]
                else:
                    section[name][key] = (directory / value).resolve()
    config["layout"] = OmegaConf.to_container(
        OmegaConf.load(directory / config["layout"]), resolve=True, throw_on_missing=True
    )
    return config


MODEL_MARKERS = {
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
}
MODEL_MARKER_COLOR = "#333333"
BACKDROP_COLOR = "#e4e4e4"

MODEL_COLORS: dict[str, str] = {name: to_hex(BASELINE_COLORS[name]) for name in MODEL_MARKERS}
