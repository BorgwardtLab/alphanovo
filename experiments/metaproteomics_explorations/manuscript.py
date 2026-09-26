"""Shared manuscript configuration for the metaproteomics exploration.

One home for everything more than one module in this experiment must agree on: the
prediction-quality floors, the page measures and rc context the artwork is authored under,
the publication export helper, and the class palette. figures.py, cli.py and
dda_verification.py import from here, so none of them has to import another figure
module to read a constant.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.figure
from matplotlib.colors import to_hex
from PIL import Image

from alphanovo.utils.figures.colors import BaseColors, BasePalettes
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import save_figure
from alphanovo.utils.figures.fonts import MANUSCRIPT_RCPARAMS, assert_manuscript_font

# The analysis-wide prediction cuts, stated once. Every consumer -- the match table, the
# mass sweep, both verification FASTA builders -- must apply the same values or their
# denominators silently diverge: a search space built at one floor stops matching the
# peptides the figures count at another. The SLURM scripts restate these on their command
# lines deliberately, as the submission record.
MIN_SCORE = 0.9
MIN_LENGTH = 9
# Spectrum-resolved residue positions (pattern letters outside bag brackets); the
# measurement behind the value is resolved_floor_evidence.py.
MIN_RESOLVED = 9

# The page measure this experiment's artwork is authored at.
DOUBLE_COLUMN_MM = plot_settings.preset_sizes["1"]
# The target journal's artwork ceiling. Nothing here chooses a height from it -- the composite
# solves its own -- but a solved height that crosses it is a layout bug, not a tall figure.
MAX_FIGURE_HEIGHT_MM = 170
# The preview uses fewer pixels than the publication raster; vector text remains editable.
PREVIEW_DPI = 200
# Every panel in this experiment is a dense tile, so its body type sits at the bottom of the
# journal's 5-7 pt band rather than in the middle of it: the shared manuscript rcParams put
# axis labels, ticks and legends one step up, which buys nothing here and costs the donut a
# third of its ring and the schematic real column width. The sizes still come from
# `plot_settings`, one step down the same scale, so no literal enters a `fontsize=` argument.
BODY_PT = plot_settings.font_sizes["small"]
EXPERIMENT_RCPARAMS = MANUSCRIPT_RCPARAMS | {
    "font.size": BODY_PT,
    "axes.labelsize": BODY_PT,
    "axes.titlesize": BODY_PT,
    "xtick.labelsize": BODY_PT,
    "ytick.labelsize": BODY_PT,
    "legend.fontsize": BODY_PT,
    "legend.title_fontsize": BODY_PT,
}


@contextmanager
def manuscript_style() -> Iterator[None]:
    """Draw under the experiment rcParams, refusing matplotlib's silent font fallback.

    Every geometry the figure modules solve -- label collisions, reserved bands, ink fill --
    is measured from rendered text extents, so a machine without Arimo would not merely
    restyle the figure, it would lay it out against a different face's metrics. Fail instead.
    """
    assert_manuscript_font()
    with mpl.rc_context(EXPERIMENT_RCPARAMS):
        yield


def mm_to_inches(value: float) -> float:
    """Convert millimetres to inches."""
    return value / 25.4


def publication_figure_size(width_mm: float, height_mm: float) -> tuple[float, float]:
    """Return a publication figure size in Matplotlib inches."""
    return mm_to_inches(width_mm), mm_to_inches(height_mm)


def export_matplotlib_publication_figure(
    fig: mpl.figure.Figure,
    output_stem: Path,
    preview: Path | None = None,
) -> dict[str, Path]:
    """Export editable PDF/SVG plus a publication-resolution PNG and an optional preview.

    Render publication artifacts inside the manuscript font context. Derive the preview
    from the publication PNG rather than drawing the figure again: raster font metrics
    change with DPI, which can clip a tightly fitted legend at the preview resolution.
    """
    paths = {suffix: output_stem.with_suffix(f".{suffix}") for suffix in ("pdf", "svg", "png")}
    paths["pdf"].parent.mkdir(parents=True, exist_ok=True)
    with manuscript_style():
        save_figure(fig, paths["pdf"].name, paths["pdf"].parent)
        save_figure(fig, paths["svg"].name, paths["svg"].parent)
        save_figure(fig, paths["png"].name, paths["png"].parent, dpi=plot_settings.resolution["dpi"])
    if preview is not None:
        preview.parent.mkdir(parents=True, exist_ok=True)
        scale = PREVIEW_DPI / plot_settings.resolution["dpi"]
        with Image.open(paths["png"]) as image:
            size = (round(image.width * scale), round(image.height * scale))
            image.resize(size, Image.Resampling.LANCZOS).save(preview, dpi=(PREVIEW_DPI, PREVIEW_DPI))
    return paths


# Source categories draw the first three entries of the shared qualitative palette in a
# fixed order so microbial/human/contaminant stay visually distinct and stable across every
# figure that names them.
_SOURCE_PALETTE = BasePalettes.get("qualitative", n=3)
SOURCE_COLORS = {
    "microbial": to_hex(_SOURCE_PALETTE[0]),
    "human": to_hex(_SOURCE_PALETTE[1]),
    "contaminant": to_hex(_SOURCE_PALETTE[2]),
}
# cli.py's per-sample source breakdown reuses these so its bars, the composite's violin and any
# later figure agree on what microbial/human/contaminant look like. The two "not mapped"
# categories stay grey, kept distinct as a lighter (unmatched) and darker (unsearchable) grey.
CLASS_COLORS = {
    "microbial": SOURCE_COLORS["microbial"],
    "human": SOURCE_COLORS["human"],
    "contaminant": SOURCE_COLORS["contaminant"],
    "unmatched": to_hex(BaseColors.get("grey", lighten=0.35)),
    "unsearchable": to_hex(BaseColors.get("grey", lighten=-0.35)),
}
