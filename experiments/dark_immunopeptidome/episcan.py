"""Supplementary Data 2 and the supplementary EpiScan figure of one Figure 6 level.

The EpiScan screen measured HLA-A*02:01 stabilization by synthetic peptides. Every screened
sequence that the noncanonical DIA population reaches (``screen_reidentified.csv``) is paired with
each noncanonical detection that reaches it after I/L normalization or through up to
``max_substitutions`` isobaric substitutions, at the fewest substitutions that reach it. Variants
are generated from the detection, as in :func:`experiments.dark_immunopeptidome.tables.screen_overlap`,
so a detected D or E can stand for a screened N or Q. A screened sequence is I/L-identical when one
of its pairs needs no substitution, and isobaric-only otherwise. Supplementary Data 2 joins each
screened sequence to its NetMHCpan eluted-ligand rank and its paired detections. The figure plots
that rank and the two screening replicates against the mean response.
"""

from pathlib import Path
from typing import cast

import hydra
import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from omegaconf import OmegaConf

from alphanovo.utils.figures.colors import BLUE, INK, MUTED
from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import apply_panel_style, stylize
from alphanovo.utils.logging import configure_logging
from alphanovo.utils.mass_equivalent import build_swap_table, variants_by_depth
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.dark_immunopeptidome import mpnst_dia
from experiments.dark_immunopeptidome.tables import join_binding_predictions

app = typer.Typer(add_completion=False)
CATEGORY_NAMES = {mpnst_dia.NOVEL: "Unassigned"}
IDENTICAL, ISOBARIC = "I/L-identical", "isobaric-only"
PAIR_COLUMNS = [
    "screened_peptide",
    "positive",
    "DIA_assignment",
    "substitution_depth",
    "origin",
    "source_category",
    "source_cell_lines",
]
PEPTIDE_COLUMNS = {
    "peptide": "screened_peptide",
    "length": "length",
    "rank": "screen_rank",
    "replicate_1": "replicate_1",
    "replicate_2": "replicate_2",
    "weighted_log2fc": "mean_weighted_log2fc",
    "is_binder": "positive_response",
}


def crosswalk(
    screen: pd.DataFrame, detections: pd.DataFrame, wells: dict[str, str], max_substitutions: int
) -> pd.DataFrame:
    """Pair each screened sequence with every noncanonical detection that reaches it.

    Parameters
    ----------
    screen : pandas.DataFrame
        ``screen_reidentified.csv``, ordered by its ``rank`` column.
    detections : pandas.DataFrame
        ``mpnst_detections.csv`` with one boolean column per well.
    wells : dict of str to str
        Cell line of each well.
    max_substitutions : int
        Deepest isobaric substitution count after I/L normalization.

    Returns
    -------
    pandas.DataFrame
        One row per pair with the screened sequence, its response, the I/L-normalized detection,
        the fewest substitutions that pair them, the detection's origin and source category, and
        the cell lines that detected it.

    Raises
    ------
    ValueError
        If a screened sequence reaches no noncanonical detection.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.dark_immunopeptidome.episcan import crosswalk
    >>> screen = pd.DataFrame({"peptide": ["SLNDLLK"], "rank": [1], "is_binder": [True]})
    >>> detections = pd.DataFrame(
    ...     {"peptide": ["SLDDLLK"], "population": ["Noncanonical"], "origin": ["alphanovo"],
    ...      "category": ["Novel"], "C7": [True], "C9": [False]}
    ... )
    >>> pairs = crosswalk(screen, detections, {"C7": "NF90-8", "C9": "S462"}, 2)
    >>> pairs[["DIA_assignment", "substitution_depth", "source_category", "source_cell_lines"]].to_numpy().tolist()
    [['SIDDIIK', 1, 'Unassigned', 'NF90-8']]
    """
    noncanonical = detections[detections["population"].eq(mpnst_dia.NONCANONICAL)]
    assignment = noncanonical["peptide"].map(normalize_peptide_sequence)
    found = noncanonical[list(wells)].apply(lambda row: {wells[well] for well in wells if row[well]}, axis=1)
    cells = found.groupby(assignment).agg(lambda sets: ";".join(sorted(set().union(*sets))))
    sources = noncanonical.assign(DIA_assignment=assignment).drop_duplicates("DIA_assignment")
    screened = dict(zip(screen["peptide"].map(normalize_peptide_sequence), screen["peptide"], strict=True))
    positive = dict(zip(screen["peptide"], screen["is_binder"].astype(bool), strict=True))
    table = build_swap_table()
    rows = []
    for row in sources.itertuples(index=False):
        reached = {row.DIA_assignment: 0}
        for depth, variants in enumerate(variants_by_depth(row.DIA_assignment, table, max_substitutions), start=1):
            reached.update({variant: depth for variant in variants if variant not in reached})
        rows.extend(
            {
                "screened_peptide": screened[variant],
                "positive": positive[screened[variant]],
                "DIA_assignment": row.DIA_assignment,
                "substitution_depth": depth,
                "origin": row.origin,
                "source_category": CATEGORY_NAMES.get(row.category, row.category),
                "source_cell_lines": cells[row.DIA_assignment],
            }
            for variant, depth in reached.items()
            if variant in screened
        )
    pairs = pd.DataFrame(rows, columns=PAIR_COLUMNS)
    missing = set(screen["peptide"]) - set(pairs["screened_peptide"])
    if missing:
        raise ValueError(f"{len(missing)} screened sequences reach no noncanonical detection: {sorted(missing)[:5]}")
    rank = dict(zip(screen["peptide"], screen["rank"], strict=True))
    return pairs.sort_values(
        ["screened_peptide", "DIA_assignment"],
        key=lambda column: column.map(rank) if column.name == "screened_peptide" else column,
        ignore_index=True,
    )


def peptide_table(screen: pd.DataFrame, predictions: pd.DataFrame, pairs: pd.DataFrame, allele: str) -> pd.DataFrame:
    """One row per screened sequence with its EL rank and the detections paired with it.

    Parameters
    ----------
    screen : pandas.DataFrame
        ``screen_reidentified.csv``.
    predictions : pandas.DataFrame
        NetMHCpan predictions of the exact assay sequences.
    pairs : pandas.DataFrame
        Output of :func:`crosswalk`.
    allele : str
        Allele of the predictions.

    Returns
    -------
    pandas.DataFrame
        The screen measurements, ``sequence_correspondence``, the prediction and, joined by ``;``,
        the paired detections with their source categories and cell lines, ordered by screen rank.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.dark_immunopeptidome.episcan import peptide_table
    >>> screen = pd.DataFrame({"peptide": ["SLNDLLK"], "length": [7], "rank": [1], "replicate_1": [0.5],
    ...     "replicate_2": [0.7], "weighted_log2fc": [0.6], "is_binder": [True]})
    >>> predictions = pd.DataFrame({"peptide": ["SLNDLLK"], "allele": ["HLA-A02:01"], "score_el": [0.9],
    ...     "rank_el_percent": [0.1]})
    >>> pairs = pd.DataFrame({"screened_peptide": ["SLNDLLK"] * 2, "DIA_assignment": ["SIDDIIK", "SINDIIK"],
    ...     "substitution_depth": [1, 0], "source_category": ["Unassigned"] * 2,
    ...     "source_cell_lines": ["S462", "NF90-8;S462"]})
    >>> table = peptide_table(screen, predictions, pairs, "HLA-A02:01")
    >>> table.loc[0, ["sequence_correspondence", "DIA_assignments", "source_cell_lines"]].tolist()
    ['I/L-identical', 'SIDDIIK;SINDIIK', 'NF90-8;S462']
    >>> int(table.loc[0, "compatible_assignments"])
    2
    """
    joined = join_binding_predictions(screen, predictions, allele)
    grouped = pairs.groupby("screened_peptide")
    mapped = pd.DataFrame(
        {
            "DIA_assignments": grouped["DIA_assignment"].agg(lambda values: ";".join(sorted(set(values)))),
            "minimum_substitution_depth": grouped["substitution_depth"].min(),
            "source_categories": grouped["source_category"].agg(lambda values: ";".join(sorted(set(values)))),
            "source_cell_lines": grouped["source_cell_lines"].agg(
                lambda values: ";".join(sorted(set(";".join(values).split(";"))))
            ),
            "compatible_assignments": grouped.size(),
        }
    )
    table = joined[[*PEPTIDE_COLUMNS, "allele", "score_el", "rank_el_percent"]].rename(columns=PEPTIDE_COLUMNS)
    table = table.merge(mapped, left_on="screened_peptide", right_index=True, how="left", validate="one_to_one")
    table.insert(
        table.columns.get_loc("positive_response") + 1,
        "sequence_correspondence",
        table["minimum_substitution_depth"].map(lambda depth: IDENTICAL if depth == 0 else ISOBARIC),
    )
    return table.sort_values("screen_rank", ignore_index=True)


def group_summary(peptides: pd.DataFrame) -> pd.DataFrame:
    """Median EL rank and mean response of each sequence correspondence and response group.

    Parameters
    ----------
    peptides : pandas.DataFrame
        Output of :func:`peptide_table`.

    Returns
    -------
    pandas.DataFrame
        One row per correspondence (``all`` first) and response, with its size and medians.

    Example
    -------
    >>> import pandas as pd
    >>> from experiments.dark_immunopeptidome.episcan import group_summary
    >>> peptides = pd.DataFrame({"sequence_correspondence": ["I/L-identical", "isobaric-only", "I/L-identical"],
    ...     "positive_response": [True, True, False], "rank_el_percent": [0.1, 0.3, 9.0],
    ...     "mean_weighted_log2fc": [1.0, 0.5, -0.2]})
    >>> summary = group_summary(peptides)
    >>> print(summary[["sequence_correspondence", "positive_response", "n"]].to_string(index=False))
    sequence_correspondence  positive_response  n
                        all              False  1
                        all               True  2
              I/L-identical              False  1
              I/L-identical               True  1
              isobaric-only               True  1
    """
    groups = pd.concat([peptides.assign(sequence_correspondence="all"), peptides])
    correspondence = pd.Categorical(groups["sequence_correspondence"], ["all", IDENTICAL, ISOBARIC], ordered=True)
    return (
        groups.assign(sequence_correspondence=correspondence)
        .groupby(["sequence_correspondence", "positive_response"], observed=True)
        .agg(
            n=("rank_el_percent", "size"),
            median_rank_el_percent=("rank_el_percent", "median"),
            median_mean_weighted_log2fc=("mean_weighted_log2fc", "median"),
        )
        .reset_index()
    )


def draw(peptides: pd.DataFrame, size_pt: list[float], threshold: float) -> Figure:
    """Draw the EL rank and the two replicates against the response, with one shared key.

    Parameters
    ----------
    peptides : pandas.DataFrame
        Output of :func:`peptide_table`.
    size_pt : list of float
        Width and height of the page in points.
    threshold : float
        Mean weighted log2 fold change above which a response is positive.

    Returns
    -------
    matplotlib.figure.Figure
        Panels a and b.
    """
    apply_panel_style()
    figure, axes = plt.subplots(1, 2, figsize=[side / 72.0 for side in size_pt], dpi=plot_settings.resolution["dpi"])
    width = plot_settings.linewidths
    identical = peptides["sequence_correspondence"].eq(IDENTICAL)
    positive = peptides["positive_response"]
    for mask, marker, size in ((identical, "o", 4.0), (~identical, "^", 4.5)):
        for response, color in ((False, MUTED), (True, BLUE)):
            rows = peptides[mask & positive.eq(response)]
            style = {"s": size, "marker": marker, "color": color, "linewidths": 0, "alpha": 0.85}
            axes[0].scatter(rows["rank_el_percent"], rows["mean_weighted_log2fc"], **style)
            axes[1].scatter(rows["replicate_1"], rows["replicate_2"], **style)
    axes[0].set_xscale("log")
    axes[0].axhline(threshold, color=INK, ls=":", lw=width["small"])
    axes[0].set_xlabel("NetMHCpan EL rank (%)")
    axes[0].set_ylabel("EpiScan mean weighted log2 FC")
    axes[0].set_title(f"HLA-A*02:01 (n = {len(peptides)})")
    replicates = peptides[["replicate_1", "replicate_2"]]
    low, high = replicates.min().min(), replicates.max().max()
    axes[1].plot([low, high], [low, high], color=MUTED, lw=width["small"], zorder=1)
    axes[1].plot([low, high], [2 * threshold - low, 2 * threshold - high], color=MUTED, ls=":", lw=width["small"])
    axes[1].set_xlabel("replicate 1 weighted log2 FC")
    axes[1].set_ylabel("replicate 2 weighted log2 FC")
    axes[1].set_title(f"EpiScan replicates (n = {len(peptides)})")
    for ax in axes:
        stylize(ax)
    total, positives = len(peptides), int(positive.sum())
    handles = [
        Line2D([], [], ls="", marker="o", ms=2.2, color=BLUE, label=f"mean > {threshold} ({positives}/{total})"),
        Line2D(
            [], [], ls="", marker="o", ms=2.2, color=MUTED, label=f"mean ≤ {threshold} ({total - positives}/{total})"
        ),
        Line2D([], [], ls="", marker="o", ms=2.2, color=INK, label=f"{IDENTICAL} ({int(identical.sum())})"),
        Line2D([], [], ls="", marker="^", ms=2.2, color=INK, label=f"{ISOBARIC} ({int((~identical).sum())})"),
    ]
    legend = {key: plot_settings.legend[key] for key in ("frameon", "handletextpad", "columnspacing", "handlelength")}
    figure.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=4,
        fontsize=plot_settings.font_sizes["small"],
        **legend,
    )
    figure.subplots_adjust(left=0.1, right=0.98, top=0.88, bottom=0.19, wspace=0.33)
    for letter, ax in zip("ab", axes, strict=True):
        ax.text(
            -0.22,
            1.12,
            letter,
            transform=ax.transAxes,
            fontsize=plot_settings.font_sizes["large"],
            fontweight=plot_settings.panel_label["weight"],
            va="top",
        )
    return figure


def _config(config: Path, predicted_error: float) -> dict:
    with hydra.initialize_config_dir(version_base="1.3", config_dir=str(config.parent.resolve())):
        figures = hydra.compose(config.stem, overrides=[f"+predicted_error={predicted_error}"])
    return cast("dict", OmegaConf.to_container(figures, resolve=True))


@app.command()
def export(
    predicted_error: float = typer.Option(..., help="Predicted error level of the predictions"),
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
) -> None:
    """Write Supplementary Data 2 from the level's tables and the binding predictions."""
    cfg = _config(config, predicted_error)
    inputs, settings, outputs = (cfg["figure6"][key] for key in ("inputs", "settings", "outputs"))
    output_dir = Path(outputs["episcan"])
    output_dir.mkdir(parents=True, exist_ok=True)
    configure_logging(output_dir / "episcan.log")
    tables = Path(outputs["tables"])
    screen = pd.read_csv(tables / "screen_reidentified.csv")
    detections = pd.read_csv(tables / "mpnst_detections.csv")
    wells = {well: line for line, pair in settings["cell_line_wells"].items() for well in pair}
    pairs = crosswalk(screen, detections, wells, settings["max_substitutions"])
    predictions = pd.read_csv(inputs["binding_predictions"])
    peptides = peptide_table(screen, predictions, pairs, settings["binding_allele"])
    summary = group_summary(peptides)
    peptides.to_csv(output_dir / "screened_peptides.tsv", sep="\t", index=False)
    pairs.to_csv(output_dir / "screened_to_DIA.tsv", sep="\t", index=False)
    summary.to_csv(output_dir / "group_summary.tsv", sep="\t", index=False)
    with pd.ExcelWriter(output_dir / "episcan_binding.xlsx", engine="openpyxl") as writer:
        peptides.to_excel(writer, sheet_name="screened_peptides", index=False)
        pairs.to_excel(writer, sheet_name="MS_correspondence", index=False)
        summary.to_excel(writer, sheet_name="descriptive_summary", index=False)
    logger.info("{} screened sequences, {} pairs, written to {}", len(peptides), len(pairs), output_dir)


@app.command()
def figure(
    predicted_error: float = typer.Option(..., help="Predicted error level of the predictions"),
    config: Path = typer.Option(Path(__file__).with_name("figures.yaml"), exists=True, dir_okay=False),
) -> None:
    """Draw the supplementary EpiScan figure from Supplementary Data 2."""
    cfg = _config(config, predicted_error)
    output_dir = Path(cfg["figure6"]["outputs"]["episcan"])
    configure_logging(output_dir / "episcan.log")
    plt.switch_backend("Agg")
    peptides = pd.read_csv(output_dir / "screened_peptides.tsv", sep="\t")
    drawn = draw(peptides, cfg["layout"]["episcan"]["size_pt"], cfg["figure6"]["settings"]["binder_log2fc_threshold"])
    drawn.savefig(output_dir / "episcan_binding.pdf")
    drawn.savefig(output_dir / "episcan_binding.png", dpi=plot_settings.export["dpi"])
    logger.info("Drew {} screened sequences to {}", len(peptides), output_dir / "episcan_binding.pdf")


if __name__ == "__main__":
    app()
