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

import re
from dataclasses import dataclass
from pathlib import Path

import matplotlib as mpl
import numpy as np
import pandas as pd
import typer
from loguru import logger
from matplotlib.figure import Figure

from alphanovo.cli.extend_fasta import (
    FilterOptions,
    _aggregate_predictions,
    _build_peptide_bag_map,
    _find_mass_equivalent_matches,
    _perform_anchor_bag_search,
)
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, set_panel_title
from alphanovo.utils.peptides import normalize_peptide_sequence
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


@dataclass(frozen=True)
class DonorPeptides:
    """One donor's private peptides with the two side inputs the matcher needs.

    Attributes
    ----------
    private : set[str]
        Peptides at or above the length floor that no other donor's plasma detected.
    bags : dict[str, str]
        Peptide to its ``sequence_with_bags`` pattern, for the anchor-bag layer.
    modified : dict[str, set[str]]
        Peptide to the modified prediction strings carrying a carbamidomethyl site, which the
        mass-equivalent layer expands into its CG/GC spellings.
    """

    private: set[str]
    bags: dict[str, str]
    modified: dict[str, set[str]]


def load_donor_peptides(
    predictions_dir: Path,
    min_score: float = SCORE_CUTOFF,
    min_length: int = MIN_LENGTH,
) -> dict[str, DonorPeptides]:
    """Return each donor's private peptides, read exactly as the FASTA extension reads them.

    Parameters
    ----------
    predictions_dir : pathlib.Path
        Directory of one ``*_predictions.csv`` per donor.
    min_score : float
        Prediction score floor.
    min_length : int
        Peptide length floor.

    Returns
    -------
    dict[str, DonorPeptides]
        Donor label to its private peptides and their bag and modified-string side inputs.

    Raises
    ------
    ValueError
        If the directory does not hold exactly one prediction file per cohort donor.
    """
    options = FilterOptions(use_anchor_bags=True, mass_equiv=True)
    per_donor: dict[str, tuple[set[str], dict[str, str], dict[str, set[str]]]] = {}
    for path in sorted(predictions_dir.glob("*_predictions.csv")):
        match = re.search(r"_(Ind\d+)_", path.name)
        if match is None:
            raise ValueError(f"prediction file does not name a donor: {path}")
        donor = match.group(1)
        if donor in per_donor:
            raise ValueError(f"{donor} has more than one prediction file in {predictions_dir}")
        data = _aggregate_predictions([path], min_score, options)
        peptides = {peptide for peptide in data.peptides if len(peptide) >= min_length}
        per_donor[donor] = (peptides, _build_peptide_bag_map(data.peptides, data.bags), data.peptide_to_modified)
    if set(per_donor) != set(DONORS):
        raise ValueError(f"{predictions_dir} does not hold one prediction file per cohort donor")

    detections: dict[str, int] = {}
    for peptides, _, _ in per_donor.values():
        for peptide in peptides:
            detections[peptide] = detections.get(peptide, 0) + 1
    loaded = {}
    for donor, (peptides, bags, modified) in per_donor.items():
        private = {peptide for peptide in peptides if detections[peptide] == 1}
        if not private:
            raise ValueError(f"{donor} has no private peptide at length {min_length}")
        loaded[donor] = DonorPeptides(private=private, bags=bags, modified=modified)
    logger.info(
        "loaded {} donors, {:,} distinct peptides, {:,} private",
        len(loaded),
        len(detections),
        sum(len(entry.private) for entry in loaded.values()),
    )
    return loaded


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


def match_counts(peptides: DonorPeptides, repertoire: dict[str, str]) -> dict[str, int]:
    """Count the private peptides one repertoire explains, layer by layer.

    Parameters
    ----------
    peptides : DonorPeptides
        The row donor's private peptides and side inputs.
    repertoire : dict[str, str]
        The column donor's repertoire text.

    Returns
    -------
    dict[str, int]
        Peptides found by the exact, anchor-bag and mass-equivalent layers, and their union.
    """
    not_found, _, _ = peptide_search(peptides.private, repertoire, normalizer=normalize_peptide_sequence)
    exact = peptides.private - not_found
    by_bags, unsearchable, _ = _perform_anchor_bag_search(not_found, peptides.bags, repertoire)
    by_mass = _find_mass_equivalent_matches(
        not_found - by_bags - unsearchable,
        repertoire,
        peptide_to_modified=peptides.modified,
    )
    return {
        "exact": len(exact),
        "bags": len(by_bags),
        "mass_equiv": len(by_mass),
        "found": len(exact | by_bags | by_mass),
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
    donors = load_donor_peptides(predictions_dir, min_score, min_length)
    repertoire = repertoire_text(pool_dir, donor_index)
    column_donor = DONORS[donor_index - 1]
    rows = []
    for row_donor in DONORS:
        counts = match_counts(donors[row_donor], repertoire)
        n_private = len(donors[row_donor].private)
        rows.append(
            {
                "plasma_donor": row_donor,
                "repertoire_donor": column_donor,
                "n_private": n_private,
                **counts,
                "fraction": counts["found"] / n_private,
            }
        )
        logger.info(
            "{} -> {}: {}/{} = {:.4f}", row_donor, column_donor, counts["found"], n_private, rows[-1]["fraction"]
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
    # 0.33 (60.4 mm): 18 columns need a cell wide enough to read as a cell, and the row of
    # sparse donor labels plus the colorbar fit beside it inside the 5-7 pt band.
    fig, axm = create_figure(figsize=("0.33", "0.33"))
    ax = axm.next()
    values = matrix.to_numpy()
    image = ax.imshow(values, cmap="Blues", interpolation="nearest", aspect="equal", vmin=0)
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
