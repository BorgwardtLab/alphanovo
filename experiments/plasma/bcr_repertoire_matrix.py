"""Private plasma peptides matched against every donor's BCR repertoire.

The donor-specificity claim rests on a peptide detected in one donor's plasma being found in
that donor's repertoire and not in the seventeen others. This module measures the full
18 x 18 grid behind that claim: rows are the plasma donor a private peptide came from,
columns are the repertoire searched, and each cell is the fraction of the row donor's private
peptides the column donor's repertoire explains. The diagonal is the own-repertoire rate and
every off-diagonal cell is a stranger's, so their medians bound the effect the claim needs.

Matching is `alphanovo.cli.extend_fasta`'s, not a second implementation of it: the exact
substring layer, the anchor-bag layer for predictions that carry an unresolved region, and the
mass-equivalent layer are the same three functions the FASTA extension runs, in the same
order, on the same normalized peptides.

One column is one job: a repertoire is around 380 M residues, so the pools are loaded once per
column and every row is scanned against that one text.
"""

from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.figure import Figure

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, set_panel_title
from experiments.plasma.fasta_match import load_donor_queries, match, private_queries
from experiments.plasma.panels.panel_output import save_panel
from experiments.plasma.panels.panel_style import (
    TEXT_COLOR,
    TICK_LABEL_SIZE,
    TITLE_SIZE,
    X_LABEL_SIZE,
    Y_LABEL_SIZE,
)
from experiments.plasma.panels.plasma_panel_data import DONORS, N_DONORS

mpl.use("Agg")

app = typer.Typer(add_completion=False)

DEFAULT_PREDICTIONS_DIR = Path(
    "/fs/pool/pool-mann-borgwardt/alphanovo/kaleidoscope/predictions_no_pxd006939_ptm_holdout/plasma"
)
DEFAULT_POOL_DIR = Path(
    "/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/pools_fulldepth"
)
DEFAULT_OUT_DIR = Path("runs/plasma/bcr_repertoire_matrix")
# The score cutoff and the mass-equivalence switch the canonical BCR population is defined at
# (experiments/plasma/bcr/config.yaml). The length floor is this measurement's own: 8 keeps the
# grid comparable to the candidate table rather than to the nulls, which need 9.
SCORE_CUTOFF = 0.9
MIN_LENGTH = 8
DONOR_TICK_LABELS = tuple(donor.removeprefix("Ind") for donor in DONORS)
FONT_SMALL = plot_settings.font_sizes["small"]
LINE_SMALL = plot_settings.linewidths["small"]
LINE_MEDIUM = plot_settings.linewidths["medium"]
COLUMN_FIELDS = ("plasma_donor", "repertoire_donor", "n_private", "exact", "bags", "mass_equiv", "found", "fraction")


def repertoire_text(pool_dir: Path, donor_index: int) -> dict[str, str]:
    """Return one donor's repertoire as the single searchable text the matcher takes.

    The pool artifact joins productive AIRR records with ``*``, which no peptide contains, so a
    hit cannot span two records and the records need not be split apart to search them. The
    artifacts were written with the isobaric pair collapsed onto leucine; the repo now spells
    that alphabet with isoleucine, and since a collapsed pool holds no isoleucine the rewrite
    is exact rather than lossy.

    Parameters
    ----------
    pool_dir : pathlib.Path
        Directory of ``pool_S{index:02d}.seq.npy`` artifacts.
    donor_index : int
        One-based donor index.

    Returns
    -------
    dict[str, str]
        Single-entry mapping in the shape the FASTA matchers expect.
    """
    path = pool_dir / f"pool_S{donor_index:02d}.seq.npy"
    if not path.exists():
        raise FileNotFoundError(f"missing repertoire pool artifact: {path}")
    pool = np.load(path, mmap_mode="r").tobytes().decode("ascii").replace("L", "I")
    logger.info("repertoire S{:02d}: {:,} residues", donor_index, len(pool))
    return {f"pool_S{donor_index:02d}": pool}


def _row_counts(row_donor: str, column_donor: str, queries: dict, repertoire: dict[str, str]) -> dict[str, object]:
    """Return one grid cell: the layer counts and the fraction of the row's private peptides."""
    result = match(queries[row_donor], repertoire)
    n_private = len(queries[row_donor].peptides)
    found = len(result.found)
    return {
        "plasma_donor": row_donor,
        "repertoire_donor": column_donor,
        "n_private": n_private,
        "exact": len(result.exact),
        "bags": len(result.bags),
        "mass_equiv": len(result.mass_equiv),
        "found": found,
        "fraction": found / n_private,
    }


@app.command()
def column(  # noqa: PLR0913 - one option per input path and threshold; a bundle would hide them
    donor_index: int = typer.Option(..., min=1, max=N_DONORS, help="One-based repertoire donor to search."),
    predictions_dir: Path = typer.Option(DEFAULT_PREDICTIONS_DIR, help="Directory of per-donor prediction CSVs."),
    pool_dir: Path = typer.Option(DEFAULT_POOL_DIR, help="Full-depth repertoire pool artifacts."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Destination for the per-column table."),
    min_score: float = typer.Option(SCORE_CUTOFF, help="Prediction score floor."),
    min_length: int = typer.Option(MIN_LENGTH, min=1, help="Peptide length floor."),
) -> None:
    """Search every donor's private peptides against one donor's repertoire."""
    queries = private_queries(load_donor_queries(predictions_dir, min_score, min_length))
    if set(queries) != set(DONORS):
        raise ValueError(f"{predictions_dir} does not hold one prediction file per cohort donor")
    repertoire = repertoire_text(pool_dir, donor_index)
    column_donor = DONORS[donor_index - 1]
    rows = []
    for row_donor in DONORS:
        rows.append(_row_counts(row_donor, column_donor, queries, repertoire))
        logger.info(
            "{} -> {}: {}/{} = {:.4f}",
            row_donor,
            column_donor,
            rows[-1]["found"],
            rows[-1]["n_private"],
            rows[-1]["fraction"],
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"column_S{donor_index:02d}.tsv"
    pd.DataFrame(rows, columns=list(COLUMN_FIELDS)).to_csv(path, sep="\t", index=False)
    logger.info("wrote {}", path)


def load_matrix(matrix_dir: Path) -> pd.DataFrame:
    """Return the assembled fraction matrix, rows plasma donor and columns repertoire donor.

    Parameters
    ----------
    matrix_dir : pathlib.Path
        Directory of per-column tables.

    Returns
    -------
    pandas.DataFrame
        Fractions indexed by plasma donor with one column per repertoire donor.

    Raises
    ------
    ValueError
        If the per-column tables do not cover the cohort exactly once.
    """
    tables = [pd.read_csv(path, sep="\t") for path in sorted(matrix_dir.glob("column_S*.tsv"))]
    if not tables:
        raise ValueError(f"no per-column tables in {matrix_dir}")
    cells = pd.concat(tables, ignore_index=True)
    matrix = cells.pivot_table(index="plasma_donor", columns="repertoire_donor", values="fraction")
    matrix = matrix.reindex(index=list(DONORS), columns=list(DONORS))
    if matrix.isna().to_numpy().any():
        missing = [(row, column) for row in DONORS for column in DONORS if pd.isna(matrix.loc[row, column])]
        raise ValueError(f"the matrix is missing {len(missing)} cells, first {missing[:3]}")
    return matrix


def _draw_matrix(matrix: pd.DataFrame, denominators: pd.Series) -> Figure:
    # 0.4 x 0.33 (73.2 x 60.4 mm): the smallest preset pair whose ink clears 92% of both axes,
    # measured on the emitted raster. The grid is square and the colorbar takes width, so a square
    # canvas leaves 19% of its height empty; the wider canvas is the one the content asks for.
    fig, axm = create_figure(figsize=("0.4", "0.33"))
    ax = axm.next()
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", interpolation="nearest", aspect="equal", vmin=0)
    # The shared style draws a grid, which over a heatmap lands on top of the cells it is meant
    # to separate and reads as data.
    ax.grid(visible=False)
    for index in range(N_DONORS):
        # The diagonal is the claim; outlining it keeps it readable at a 3 mm cell, where a
        # number would not fit and the colour alone does not say which cell is the owner's.
        ax.add_patch(
            mpl.patches.Rectangle(
                (index - 0.5, index - 0.5),
                1.0,
                1.0,
                fill=False,
                edgecolor=TEXT_COLOR,
                linewidth=LINE_MEDIUM,
            )
        )
    sparse_ticks = range(0, N_DONORS, 3)
    sparse_labels = [DONOR_TICK_LABELS[index] for index in sparse_ticks]
    ax.set_xticks(sparse_ticks, sparse_labels)
    ax.set_yticks(sparse_ticks, sparse_labels)
    ax.set_xlabel("BCR repertoire searched", fontsize=X_LABEL_SIZE)
    ax.set_ylabel(
        f"Plasma donor ({denominators.min():,}-{denominators.max():,} private peptides)",
        fontsize=Y_LABEL_SIZE,
    )
    ax.tick_params(axis="both", length=0, pad=1, labelsize=TICK_LABEL_SIZE)
    set_panel_title(fig, ax, "Private peptides found in each repertoire", fontsize=TITLE_SIZE)
    colorbar = fig.colorbar(image, ax=ax, fraction=0.047, pad=0.025)
    colorbar.set_label("Fraction of the row's private peptides", fontsize=FONT_SMALL)
    colorbar.ax.tick_params(labelsize=TICK_LABEL_SIZE, width=LINE_SMALL, length=2)
    return fig


@app.command()
def combine(
    matrix_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Directory of per-column tables."),
    out_dir: Path = typer.Option(DEFAULT_OUT_DIR, help="Destination for the matrix table and panel."),
) -> None:
    """Assemble the grid, report the diagonal against the off-diagonal, and draw the panel."""
    matrix = load_matrix(matrix_dir)
    cells = pd.concat([pd.read_csv(path, sep="\t") for path in sorted(matrix_dir.glob("column_S*.tsv"))])
    denominators = cells.groupby("plasma_donor")["n_private"].first().reindex(list(DONORS))

    values = matrix.to_numpy()
    diagonal = np.diag(values)
    off_diagonal = values[~np.eye(N_DONORS, dtype=bool)]
    median_diagonal = float(np.median(diagonal))
    median_off = float(np.median(off_diagonal))

    out_dir.mkdir(parents=True, exist_ok=True)
    matrix.to_csv(out_dir / "donor_repertoire_matrix.tsv", sep="\t")
    summary = pd.DataFrame(
        [
            {
                "median_diagonal": median_diagonal,
                "median_off_diagonal": median_off,
                "ratio": median_diagonal / median_off,
                "min_diagonal": float(diagonal.min()),
                "max_off_diagonal": float(off_diagonal.max()),
                "donors_above_every_stranger": int(
                    sum(diagonal[index] > np.max(np.delete(values[index], index)) for index in range(N_DONORS))
                ),
            }
        ]
    )
    summary.to_csv(out_dir / "donor_repertoire_summary.tsv", sep="\t", index=False)
    logger.info(
        "median diagonal {:.4f} vs median off-diagonal {:.4f} ({:.2f}x); own repertoire beats every "
        "stranger for {}/{} donors",
        median_diagonal,
        median_off,
        median_diagonal / median_off,
        int(summary.loc[0, "donors_above_every_stranger"]),
        N_DONORS,
    )
    save_panel(_draw_matrix(matrix, denominators), out_dir, "bcr_repertoire_matrix")


if __name__ == "__main__":
    app()
