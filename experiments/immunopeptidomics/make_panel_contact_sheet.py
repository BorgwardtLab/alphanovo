"""Contact sheet of all harmonized panel tiles, so you can pick what goes in the final panel.

Lays every PNG in the shared panels directory into a labelled grid. Run after the tile scripts.

    uv run python -m experiments.immunopeptidomics.make_panel_contact_sheet
"""

import math

import matplotlib.image as mpimg
import matplotlib.pyplot as plt

from experiments.immunopeptidomics.shared.panel_style import PANELS_DIR, apply_panel_style


def main() -> None:
    apply_panel_style()
    tiles = sorted(p for p in PANELS_DIR.glob("*.png") if p.stem != "contact_sheet")
    if not tiles:
        raise FileNotFoundError(f"no tiles in {PANELS_DIR}")

    ncols = 3
    nrows = math.ceil(len(tiles) / ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(12, 4.0 * nrows))
    axes = axes.ravel() if len(tiles) > 1 else [axes]

    for ax, tile in zip(axes, tiles, strict=False):
        ax.imshow(mpimg.imread(tile))
        ax.set_title(tile.stem, fontsize=8, fontweight="bold")
        ax.axis("off")
    for ax in axes[len(tiles) :]:
        ax.axis("off")

    fig.suptitle(f"Harmonized panel tiles ({len(tiles)}) — pick elements for the panel", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.99))
    for ext in ("png", "pdf"):
        fig.savefig(PANELS_DIR / f"contact_sheet.{ext}", dpi=150, bbox_inches="tight")
    print(f"wrote contact_sheet.png/.pdf with {len(tiles)} tiles")


if __name__ == "__main__":
    main()
