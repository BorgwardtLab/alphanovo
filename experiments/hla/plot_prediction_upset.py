"""Plot prediction overlaps as an UpSet-style plot."""

import re
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from filter_9mers import VALID_AA, normalize_il, strip_annotations
from loguru import logger

app = typer.Typer()

SHARED_HLA_PIPELINE_DATA_DIR = Path("/fs/pool/pool-mann-borgwardt/alphanovo/figure_data/hla/logo_binder_pipeline/data")
LABEL_RE = re.compile(r"_(TYW2|wt)_(\d+)_predictions\.csv$")


def label_from_path(path: Path) -> str:
    """Create a compact set label from a prediction CSV path.

    Parameters
    ----------
    path : Path
        Prediction CSV path.

    Returns
    -------
    str
        Compact label such as ``TYW2_1`` or ``WT_1``.
    """
    match = LABEL_RE.search(path.name)
    if match is None:
        return path.stem.replace("_predictions", "")

    condition, replicate = match.groups()
    return f"{condition.upper()}_{replicate}"


def prepare_peptide(sequence: object, length: int, *, apply_il_normalization: bool) -> str | None:
    """Clean a prediction sequence for overlap and binder matching.

    Parameters
    ----------
    sequence : object
        Raw prediction value.
    length : int
        Required peptide length.
    apply_il_normalization : bool
        If True, replace leucine with isoleucine.

    Returns
    -------
    str | None
        Clean peptide, or None when it is invalid for the selected length.
    """
    if pd.isna(sequence):
        return None
    peptide = strip_annotations(str(sequence))
    if len(peptide) != length or not all(residue in VALID_AA for residue in peptide):
        return None
    if apply_il_normalization:
        peptide = normalize_il(peptide)
    return peptide


def load_binder_peptides(path: Path) -> set[str]:
    """Load unique binder peptides from a NetMHCpan binding prediction TSV.

    Parameters
    ----------
    path : Path
        TSV with a ``peptide`` column.

    Returns
    -------
    set[str]
        Unique binder peptides.
    """
    binders = pd.read_csv(path, sep="\t", usecols=["peptide"])
    return set(binders["peptide"].dropna().astype(str).unique())


def load_prediction_set(  # noqa: PLR0913
    path: Path,
    sequence_column: str,
    score_column: str,
    score_threshold: float | None,
    binder_peptides: set[str] | None,
    peptide_length: int,
    *,
    apply_il_normalization: bool,
) -> tuple[set[str], pd.Series]:
    """Load unique peptide predictions from one CSV.

    Parameters
    ----------
    path : Path
        Prediction CSV path.
    sequence_column : str
        Column containing peptide identifiers used for overlap.
    score_column : str
        Column containing prediction scores.
    score_threshold : float | None
        Minimum score to retain. If None, no score filter is applied.
    binder_peptides : set[str] | None
        Optional binder peptide subset to retain.
    peptide_length : int
        Required peptide length.
    apply_il_normalization : bool
        If True, replace leucine with isoleucine.

    Returns
    -------
    tuple[set[str], pandas.Series]
        Unique peptide set and maximum retained score per peptide.
    """
    data = pd.read_csv(path, usecols=[sequence_column, score_column])
    if score_threshold is not None:
        data = data.loc[data[score_column] >= score_threshold]

    data = data.dropna(subset=[sequence_column]).copy()
    data["peptide"] = data[sequence_column].map(
        lambda sequence: prepare_peptide(sequence, peptide_length, apply_il_normalization=apply_il_normalization)
    )
    data = data.dropna(subset=["peptide"])
    if binder_peptides is not None:
        data = data.loc[data["peptide"].isin(binder_peptides)]

    scores = data.groupby("peptide", sort=False)[score_column].max()
    return set(scores.index), scores


def build_membership_table(  # noqa: PLR0913
    paths: list[Path],
    sequence_column: str,
    score_column: str,
    score_threshold: float | None,
    binder_peptides: set[str] | None,
    peptide_length: int,
    *,
    apply_il_normalization: bool,
) -> tuple[pd.DataFrame, list[str]]:
    """Build a peptide-by-set membership table.

    Parameters
    ----------
    paths : list[Path]
        Prediction CSV paths.
    sequence_column : str
        Column containing peptide identifiers used for overlap.
    score_column : str
        Column containing prediction scores.
    score_threshold : float | None
        Minimum score to retain. If None, no score filter is applied.
    binder_peptides : set[str] | None
        Optional binder peptide subset to retain.
    peptide_length : int
        Required peptide length.
    apply_il_normalization : bool
        If True, replace leucine with isoleucine.

    Returns
    -------
    tuple[pandas.DataFrame, list[str]]
        Membership table and ordered set labels.
    """
    labels = [label_from_path(path) for path in paths]
    if len(labels) != len(set(labels)):
        msg = f"Input labels are not unique: {labels}"
        raise ValueError(msg)

    set_by_label = {}
    score_by_label = {}
    score_text = "no score cutoff" if score_threshold is None else f"{score_column} >= {score_threshold}"
    binder_text = " binder" if binder_peptides is not None else ""
    for label, path in zip(labels, paths, strict=True):
        peptides, scores = load_prediction_set(
            path,
            sequence_column,
            score_column,
            score_threshold,
            binder_peptides,
            peptide_length,
            apply_il_normalization=apply_il_normalization,
        )
        logger.info(f"{label}: {len(peptides)} unique{binder_text} peptides with {score_text}")
        set_by_label[label] = peptides
        score_by_label[label] = scores

    all_peptides = sorted(set().union(*set_by_label.values()))
    membership = pd.DataFrame({"peptide": all_peptides})
    for label in labels:
        membership[label] = membership["peptide"].isin(set_by_label[label])
        membership[f"{label}_max_score"] = membership["peptide"].map(score_by_label[label])

    return membership, labels


def build_intersection_table(membership: pd.DataFrame, labels: list[str]) -> pd.DataFrame:
    """Count exclusive intersections for all observed membership patterns.

    Parameters
    ----------
    membership : pandas.DataFrame
        Peptide-by-set membership table.
    labels : list[str]
        Ordered set labels.

    Returns
    -------
    pandas.DataFrame
        Exclusive intersection counts sorted by decreasing count.
    """
    intersections = membership.groupby(labels, observed=True).size().reset_index(name="count").query("count > 0")
    intersections["degree"] = intersections[labels].sum(axis=1)
    intersections = intersections.loc[intersections["degree"] > 0].copy()
    intersections["sets"] = intersections[labels].apply(
        lambda row: ",".join(label for label, present in row.items() if present),
        axis=1,
    )
    intersections = intersections.sort_values(["count", "degree", "sets"], ascending=[False, False, True])
    return intersections.reset_index(drop=True)


def plot_upset(  # noqa: PLR0913
    intersections: pd.DataFrame,
    set_sizes: pd.Series,
    labels: list[str],
    output_prefix: Path,
    score_threshold: float | None,
    top_n: int,
    formats: list[str],
) -> None:
    """Render and save an UpSet-style plot.

    Parameters
    ----------
    intersections : pandas.DataFrame
        Exclusive intersection table.
    set_sizes : pandas.Series
        Number of unique peptides in each set.
    labels : list[str]
        Ordered set labels.
    output_prefix : Path
        Output path prefix without extension.
    score_threshold : float | None
        Minimum score retained in the plotted sets, or None for no cutoff.
    top_n : int
        Maximum number of intersections to draw.
    formats : list[str]
        Output formats such as ``["png", "pdf"]``.
    """
    plotted = intersections.head(top_n).reset_index(drop=True)
    x = range(len(plotted))
    row_positions = {label: idx for idx, label in enumerate(labels)}

    fig = plt.figure(figsize=(max(10, len(plotted) * 0.32), 7))
    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.6, 6],
        height_ratios=[4, 2.3],
        wspace=0.05,
        hspace=0.05,
    )
    ax_empty = fig.add_subplot(grid[0, 0])
    ax_bar = fig.add_subplot(grid[0, 1])
    ax_set = fig.add_subplot(grid[1, 0])
    ax_matrix = fig.add_subplot(grid[1, 1], sharex=ax_bar)

    ax_empty.axis("off")

    ax_bar.bar(x, plotted["count"], color="#333333", width=0.8)
    for idx, count in enumerate(plotted["count"]):
        ax_bar.text(idx, count, str(count), ha="center", va="bottom", fontsize=7, rotation=90)
    ax_bar.set_ylabel("Exclusive peptide count")
    title_suffix = "no score cutoff" if score_threshold is None else f"score >= {score_threshold:g}"
    ax_bar.set_title(f"Binder prediction overlap ({title_suffix})")
    ax_bar.spines[["top", "right"]].set_visible(False)
    ax_bar.tick_params(axis="x", labelbottom=False, bottom=False)

    for idx, row in plotted.iterrows():
        included = [row_positions[label] for label in labels if row[label]]
        if len(included) > 1:
            ax_matrix.plot([idx, idx], [min(included), max(included)], color="#333333", linewidth=1.5, zorder=1)
        for label in labels:
            y = row_positions[label]
            if row[label]:
                ax_matrix.scatter(idx, y, s=38, color="#333333", zorder=2)
            else:
                ax_matrix.scatter(idx, y, s=18, color="#d0d0d0", zorder=1)

    ax_matrix.set_yticks(list(row_positions.values()))
    ax_matrix.set_yticklabels([])
    ax_matrix.set_ylim(-0.5, len(labels) - 0.5)
    ax_matrix.set_xlabel("Exclusive intersections")
    ax_matrix.spines[["top", "right", "left"]].set_visible(False)
    ax_matrix.tick_params(axis="y", length=0)
    ax_matrix.tick_params(axis="x", bottom=False, labelbottom=False)

    y_positions = [row_positions[label] for label in labels]
    ax_set.barh(y_positions, [set_sizes[label] for label in labels], color="#666666")
    ax_set.set_yticks(y_positions)
    ax_set.set_yticklabels(labels)
    ax_set.invert_xaxis()
    ax_set.set_xlabel("Set size")
    ax_set.spines[["top", "right", "left"]].set_visible(False)
    ax_set.tick_params(axis="y", length=0)

    for axes in [ax_set, ax_matrix]:
        axes.set_ylim(-0.5, len(labels) - 0.5)

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    for fmt in formats:
        output_path = output_prefix.with_suffix(f".{fmt}")
        fig.savefig(output_path, dpi=300, bbox_inches="tight")
        logger.info(f"Saved {output_path}")
    plt.close(fig)


@app.command()
def main(  # noqa: PLR0913
    inputs: list[Path] = typer.Argument(..., help="Prediction CSV files to compare"),
    output_prefix: Path = typer.Option(
        SHARED_HLA_PIPELINE_DATA_DIR / "bench/ms5_2207_e13/10ms/prediction_upset_score_0_9",
        "--output-prefix",
        "-o",
        help="Output path prefix without extension",
    ),
    score_threshold: float = typer.Option(0.9, "--score-threshold", help="Minimum score to retain"),
    no_score_cutoff: bool = typer.Option(  # noqa: FBT001
        default=False,
        help="Disable score filtering",
    ),
    binder_predictions: Path | None = typer.Option(
        None,
        "--binder-predictions",
        help="Optional NetMHCpan binding_predictions.tsv; only these binder peptides are retained",
    ),
    peptide_length: int = typer.Option(9, "--peptide-length", help="Required peptide length for overlap"),
    il_normalize: bool = typer.Option(  # noqa: FBT001
        default=True,
        help="Replace L with I before matching overlaps and binders",
    ),
    sequence_column: str = typer.Option(
        "peptide_prediction_detokenized_unmodified",
        "--sequence-column",
        help="Column used as the prediction identity",
    ),
    score_column: str = typer.Option("score", "--score-column", help="Score column to threshold"),
    top_n: int = typer.Option(40, "--top-n", help="Maximum number of intersections to plot"),
    output_format: str = typer.Option("png,pdf", "--format", help="Comma-separated output formats"),
) -> None:
    """Create an UpSet-style plot for prediction overlaps."""
    for path in inputs:
        if not path.exists():
            msg = f"Input file not found: {path}"
            raise FileNotFoundError(msg)

    active_score_threshold = None if no_score_cutoff else score_threshold
    binder_peptides = load_binder_peptides(binder_predictions) if binder_predictions is not None else None
    if binder_peptides is not None:
        logger.info(f"Loaded {len(binder_peptides)} unique binder peptides from {binder_predictions}")

    membership, labels = build_membership_table(
        inputs,
        sequence_column,
        score_column,
        active_score_threshold,
        binder_peptides,
        peptide_length,
        apply_il_normalization=il_normalize,
    )
    intersections = build_intersection_table(membership, labels)
    set_sizes = membership[labels].sum().astype(int)
    formats = [fmt.strip() for fmt in output_format.split(",") if fmt.strip()]

    output_prefix.parent.mkdir(parents=True, exist_ok=True)
    membership_path = output_prefix.with_name(f"{output_prefix.name}_membership.tsv")
    intersections_path = output_prefix.with_name(f"{output_prefix.name}_intersections.tsv")
    membership.to_csv(membership_path, sep="\t", index=False)
    intersections.to_csv(intersections_path, sep="\t", index=False)
    logger.info(f"Saved {membership_path}")
    logger.info(f"Saved {intersections_path}")

    plot_upset(intersections, set_sizes, labels, output_prefix, active_score_threshold, top_n, formats)


if __name__ == "__main__":
    app()
