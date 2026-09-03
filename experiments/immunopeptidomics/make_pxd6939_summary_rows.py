"""Render unlettered 183 mm layout previews from the standalone PXD006939 panel tiles.

The PNG-backed rows are proofing artifacts, not replacements for the editable vector PDFs. Publication
assembly continues to use the standalone panels so their text stays editable and each panel can be moved or
resized independently.

    uv run python -m experiments.immunopeptidomics.make_pxd6939_summary_rows --deleaked
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.image as mpimg
import matplotlib.pyplot as plt
import typer

from experiments.immunopeptidomics.shared.panel_style import (
    DBL_W,
    DPI,
    PANELS_DIR,
    apply_panel_style,
    save_figure_formats,
)

ROW_HEIGHT_IN = 1.10
_PANEL_NAMES = (
    "recall",
    "precision",
    "motif_mirror_top",
    "denovo_vs_search",
    "confidence_yield",
)
ROW_SPECS = {hla_type: tuple(f"pxd6939_{hla_type}_{panel}" for panel in _PANEL_NAMES) for hla_type in ("hla1", "hla2")}

app = typer.Typer(add_completion=False, help=__doc__)


def _save_fixed_canvas(fig: plt.Figure, out_dir: Path, name: str) -> Path:
    with mpl.rc_context({"savefig.bbox": None}):
        return save_figure_formats(fig, out_dir, name, savefig_kwargs={"dpi": DPI})


def render_row(hla_type: str, *, deleaked: bool, panels_dir: Path = PANELS_DIR) -> Path:
    """Render one five-part HLA summary-row preview.

    Parameters
    ----------
    hla_type : str
        ``"hla1"`` or ``"hla2"``.
    deleaked : bool
        Select the construction-time-holdout tiles for all five ground-truth-dependent panels.
    panels_dir : Path
        Directory containing the standalone panel PNGs and receiving the preview.

    Returns
    -------
    Path
        Written preview PNG; a PDF with the same basename is written beside it.
    """
    if hla_type not in ROW_SPECS:
        raise ValueError(f"hla_type must be one of {sorted(ROW_SPECS)}, got {hla_type!r}")
    panel_stems = ROW_SPECS[hla_type]
    suffix = "_deleaked" if deleaked else ""
    paths = [panels_dir / f"{stem}{suffix}.png" for stem in panel_stems]
    if missing := [path for path in paths if not path.exists()]:
        raise FileNotFoundError(f"missing {hla_type} row panels: {missing}")
    images = [mpimg.imread(path) for path in paths]
    width_ratios = [image.shape[1] / image.shape[0] for image in images]

    fig = plt.figure(figsize=(DBL_W, ROW_HEIGHT_IN), constrained_layout=False)
    grid = fig.add_gridspec(
        1,
        len(paths),
        width_ratios=width_ratios,
        left=0.005,
        right=0.995,
        bottom=0.005,
        top=0.995,
        wspace=0.015,
    )
    for index, image in enumerate(images):
        ax = fig.add_subplot(grid[0, index])
        ax.imshow(image)
        ax.set_axis_off()
    output_name = f"pxd6939_{hla_type}_summary_row{suffix}"
    output = _save_fixed_canvas(fig, panels_dir, output_name)
    plt.close(fig)
    return output


@app.command()
def main(
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Panel directory and preview destination."),
    *,
    deleaked: bool = typer.Option(default=False, help="Use construction-time-holdout panel tiles."),
) -> None:
    """Render one exact-width preview row for each HLA type."""
    apply_panel_style()
    for hla_type in ROW_SPECS:
        path = render_row(hla_type, deleaked=deleaked, panels_dir=out_dir)
        print(f"saved {path.stem}.{{pdf,png}} to {path.parent} (183 mm wide)")


if __name__ == "__main__":
    app()
