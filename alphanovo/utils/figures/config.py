"""Visual configuration for consistent matplotlib styling across figures."""

from pathlib import Path

from omegaconf import OmegaConf

from matplotlib import font_manager, style
from matplotlib.colors import to_hex, to_rgb

from alphanovo.utils.figures.baselines import baseline_hex

_STYLE_PATH = Path(__file__).parent / "style.mplstyle"


def setup_fonts() -> None:
    """Set up Roboto fonts for matplotlib."""
    roboto_dir = Path.home() / ".local/share/fonts/Roboto"
    for fname in [
        "Roboto-VariableFont_wdth,wght.ttf",
        "Roboto-Italic-VariableFont_wdth,wght.ttf",
        "Roboto-Regular.ttf",
        "Roboto-Bold.ttf",
    ]:
        p = roboto_dir / fname
        if p.exists():
            font_manager.fontManager.addfont(str(p))


FONT_SIZES = {
    "title": 20,
    "axes_label": 22,
    "tick_label": 14,
    "legend": 20,
    "axes_title": 18,
    "species_label": 20,
    "bar_annotation": 17,
}


def apply_style() -> None:
    """Apply consistent matplotlib styling from the bundled stylesheet."""
    setup_fonts()
    style.use(_STYLE_PATH)


def lighten_color(color: str, amount: float = 0.25) -> str:
    """Return a lighter shade of color by blending it with white.

    Parameters
    ----------
    color : str
        A hex color string.
    amount : float, optional
        Blend factor where 0 returns the original color and 1 returns white.

    Returns
    -------
    str
        The lightened color as hex string.
    """
    r, g, b = to_rgb(color)
    r += (1 - r) * amount
    g += (1 - g) * amount
    b += (1 - b) * amount
    return to_hex((r, g, b), keep_alpha=False)


# Model identity by marker shape -- a non-colour channel -- so figures that draw amino-acid
# sequence logos keep colour for residue chemistry without the model markers competing. Each
# model's glyph is shared across the HLA-I and HLA-II panels.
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

# Resolved from baselines.yaml, the one registry, so a model reads as the same colour in the HLA
# panels and in the species benchmark panels. NEVER put a literal hex code here or in a plotting
# script: this dict previously held its own assignment, which is how CasaNovo ended up #66CCEE here
# and #EE6677 in the benchmark figures, and how InstaNovo and InstaNovo+ came to share one hue.
MODEL_COLORS: dict[str, str] = {name: baseline_hex(name) for name in MODEL_MARKERS}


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
