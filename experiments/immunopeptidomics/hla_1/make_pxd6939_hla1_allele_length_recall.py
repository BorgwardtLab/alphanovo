"""PXD006939 HLA-I de novo recall (or precision) vs peptide length, resolved per allele.

The pooled length figure averages over 35 alleles at once, which hides the thing that actually varies:
each allele has its own length preference and its own anchor chemistry, so a model can be strong on the
9mer-dominated A alleles and weak on a C allele that loads 10-11mers. One facet per allele, models
overlaid, with the same pale bin-population backdrop as the pooled figure.

Samples are multi-allelic, so a GT peptide carries no allele label; peptides are attributed with
NetMHCpan-4.2 to EVERY allele they are predicted to bind (``%Rank_EL <= 2``) among the alleles of the
samples they were observed in, materialized by ``materialize_hla1_gt_allele_binders.py``. Attribution
overlaps rather than partitions, so facets are not disjoint and their populations do not sum to the
dataset. Because attribution is defined on the ground truth rather than on model output, every model is
scored against the same per-allele spectrum population.

``--deleaked`` resolves the same facets on the strict MetaPTCM v0.8.3 construction-time holdout, whose
peptides and spectrum labels are absent from the matching training split. The output basename gains a
``_deleaked`` suffix.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders merge
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall --deleaked
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import stylize
from experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_logo_binder_counts import DEFAULT_ALLELES, REF_DIR, _hla
from experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders import sample_alleles
from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import GT_ALLELE_BINDERS, MODEL_PRED_DIRS
from experiments.immunopeptidomics.hla_1.reference_binder_counts_data import reference_information_matrix
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, shared_rawbases, variant
from experiments.immunopeptidomics.shared.logo import plot_logo
from experiments.immunopeptidomics.shared.motifs import label_il_as_leucine
from experiments.immunopeptidomics.shared.panel_style import (
    MODEL_ORDER,
    PANELS_DIR,
    best_grid,
    count_backdrop,
    draw_order,
    model_color,
    models_with_eval,
    panel_figure,
    save_legend_panel,
)

METRIC_LABEL = {"recall": "exact / labelled spectra", "precision": "exact / predicted spectra"}
# Springer sn-jnl full text measure (372 pt). Author at final width so nothing is scaled during inclusion.
TEXT_WIDTH_IN = plot_settings.preset_sizes["1"] / 25.4  # 372 pt, the full one-column measure
FACET_HEIGHT_IN = 1.35  # per locus row; LOGO_SHARE of it is the reference motif, the rest the metric panel
LOGO_SHARE = 0.4  # the motif is context, so it gets the smaller half of the cell
FOOTER_IN = 0.50  # x label
MIN_CELL_WIDTH_IN = 1.2  # legibility floor for a logo + 4-point curve facet

app = typer.Typer(add_completion=False, help=__doc__)


def panel_models(*, deleaked: bool) -> list[str]:
    """Model keys with a scored eval table for this benchmark variant, in canonical panel order.

    ``MODEL_PRED_DIRS`` is the registry of every prediction directory, which is written the moment a
    model's inference campaign starts. Gating on the eval tables instead keeps a directory registered
    mid-campaign from joining a facet on a partial run set, where its denominator would not be the one
    every other model was scored against.

    Parameters
    ----------
    deleaked : bool
        Select the train/test-deleaked variant rather than the full search truth.
    """
    return models_with_eval("hla1_pxd6939", deleaked=deleaked)


def allele_mask(frame: pd.DataFrame, binders: pd.DataFrame, allele: str, genotypes: dict[str, list[str]]) -> pd.Series:
    """Rows of ``frame`` attributed to ``allele``: sample carries it, GT peptide is predicted to bind it.

    Parameters
    ----------
    frame : pd.DataFrame
        Any per-spectrum table carrying ``sample`` and ``peptide_unmod`` (the labelled set itself, or a
        model's :func:`denovo_spectra.scored_spectra` join of it).
    binders : pd.DataFrame
        Membership table from ``materialize_hla1_gt_allele_binders.py`` (``allele``, ``peptide``).
    allele : str
        Allele in ``A*02:01`` form.
    genotypes : dict[str, list[str]]
        Sample -> its alleles, from ``materialize_hla1_gt_allele_binders.sample_alleles``.

    Returns
    -------
    pd.Series
        Boolean mask aligned to ``frame``.
    """
    peptides = set(binders.loc[binders["allele"] == allele, "peptide"])
    carrying = {s for s, genotype in genotypes.items() if allele in genotype}
    return frame["sample"].isin(carrying) & frame["peptide_unmod"].isin(peptides)


def locus_rows(alleles: list[str], max_cols: int) -> list[list[str]]:
    """Rows grouped by locus -- all A rows, then B, then C -- wrapping at ``max_cols``.

    Stacking by locus is the convention the other HLA-I allele grids use (``shared/logo_binder_panel.py``):
    reading down compares loci, reading across compares alleles of the same locus, and the anchor chemistry
    that defines a locus lines up row-wise. Wrapping matters because the loci are uneven (11 A, 14 B, 10 C):
    one row per locus would force 14 columns for the full set, so each locus spans as many rows as it needs
    and the blocks stay contiguous.
    """
    rows = []
    for locus in ("A", "B", "C"):
        members = [a for a in alleles if a.replace("HLA-", "").startswith(locus)]
        rows.extend(members[i : i + max_cols] for i in range(0, len(members), max_cols))
    return rows


def draw_reference_logo(ax: plt.Axes, info: pd.DataFrame, ylim: float, title: str, *, show_ylabel: bool) -> None:
    """Reference motif above a facet's metric panel, on a shared bits ceiling.

    ``logo.plot_logo`` fixes the axis at 4.4 bits, which wastes half a band on I/L-folded class-I matrices.
    ``ylim`` is passed in so every facet keeps the same scale and glyph heights stay comparable between
    alleles. Position ticks are dropped: the metric panel below already carries an x axis. The folded I/L
    stack is drawn as ``L`` (see :func:`motifs.label_il_as_leucine`) -- same height, clearer glyph.
    """
    plot_logo(ax, label_il_as_leucine(info), show_ylabel=show_ylabel, label_fs=6, tick_fs=5)
    ax.set_ylim(0, ylim)
    ax.set_yticks([0, ylim / 2, ylim])
    if show_ylabel:
        ax.set_yticklabels([f"{t:g}" for t in (0, ylim / 2, ylim)])
    ax.set_title(title, fontsize=7, pad=2)
    # No x ticks at all: the metric panel directly below carries the shared length axis, and the tick marks
    # would otherwise pad the gap between the two.
    ax.set_xticklabels([])
    ax.tick_params(bottom=False)


def select_facets(alleles: str, gt: str, runs: set[str]) -> list[str]:
    """Alleles to facet, restricted to the genotypes the shared runs carry.

    ``ALL`` follows the ground truth's own genotypes so the facet count tracks the data rather than a
    hard-coded list -- but only over ``runs``. Taking it from the whole ground truth would add a facet per
    allele private to a sample outside the compared denominator (UWB1289's ``C*03:32``), which can only
    ever render empty.

    Parameters
    ----------
    alleles : str
        ``ALL`` or a comma-separated allele list.
    gt : str
        Ground-truth parquet carrying ``rawbase`` and the semicolon-joined ``hla`` genotype.
    runs : set[str]
        Shared run denominator.

    Returns
    -------
    list[str]
        Alleles in facet order.

    Raises
    ------
    ValueError
        If an explicitly named allele has no labelled spectra in ``runs``, rather than drawing it empty.
    """
    typing = pd.read_parquet(gt, columns=["rawbase", "hla"])
    present = {a for row in typing.loc[typing["rawbase"].isin(runs), "hla"].unique() for a in row.split(";") if a}
    if alleles.strip().upper() == "ALL":
        return sorted(present)
    facets = [a.strip() for a in alleles.split(",") if a.strip()]
    outside = [a for a in facets if a not in present]
    if outside:
        raise ValueError(f"no labelled spectra for {outside} in the {len(runs)} shared runs of {gt}")
    return facets


def load_attribution(
    facets: list[str], gt: str, runs: set[str]
) -> tuple[pd.DataFrame, dict[str, list[str]], pd.DataFrame]:
    """Labelled spectra, sample genotypes and the per-allele binder membership the facets need.

    Parameters
    ----------
    facets : list[str]
        Alleles that must have binder membership.
    gt : str
        Ground-truth parquet the labelled spectra and the sample genotypes come from, full or deleaked.
    runs : set[str]
        Shared run denominator; the labelled spectra are restricted to it so every facet's lines and its
        bin-population backdrop describe the same population.

    Raises
    ------
    ValueError
        If any requested allele has no membership rows, rather than silently drawing an empty facet.
    """
    lab = ds.load_labels(gt)
    lab = lab[lab["rawbase"].isin(runs)]
    sample_hla = sample_alleles(pd.read_parquet(gt, columns=["sample", "hla"]).drop_duplicates())
    binders = pd.read_parquet(GT_ALLELE_BINDERS)
    missing = [a for a in facets if a not in set(binders["allele"])]
    if missing:
        raise ValueError(f"no binder membership for {missing} in {GT_ALLELE_BINDERS}")
    return lab, sample_hla, binders


def facet_rows(facets: list[str], layout: str, max_cols: int) -> list[list[str]]:
    """Facets arranged into rows, either stacked by locus or packed near-square.

    ``max_cols`` is the number of facets that still fit legibly at the chosen width, so both layouts wrap
    rather than shrinking cells past readability.

    Raises
    ------
    ValueError
        On an unknown layout, rather than silently falling back to one of them.
    """
    if layout == "locus":
        return locus_rows(facets, max_cols)
    if layout == "compact":
        # Locus rows are ragged for the full set (11 A / 14 B / 10 C), stranding half a row of empty cells and
        # squeezing every panel. A near-square grid packs it instead, at the cost of the locus alignment.
        step = min(best_grid(len(facets))[1], max_cols)
        return [facets[i : i + step] for i in range(0, len(facets), step)]
    raise ValueError(f"layout must be 'locus' or 'compact', got {layout!r}")


@app.command()
def main(  # noqa: PLR0913, PLR0915
    alleles: str = typer.Option(DEFAULT_ALLELES, "--alleles", help="Comma-separated alleles, one facet each."),
    metric: str = typer.Option("recall", "--metric", help="'recall' or 'precision'."),
    lengths: str = typer.Option("8,9,10,11", "--lengths", help="Comma-separated exact peptide lengths."),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("", "--name", help="Output basename; defaults to the metric."),
    width_preset: str = typer.Option(
        "0.5", "--width-preset", help="Fraction of the 372 pt text measure: '1', '0.75', '0.5' or '0.25'."
    ),
    width_in: float = typer.Option(0.0, "--width-in", help="Explicit width in inches; overrides --width-preset."),
    layout: str = typer.Option(
        "locus", "--layout", help="'locus' stacks A/B/C in their own rows; 'compact' packs a near-square grid."
    ),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the per-allele facet grid of length-resolved recall or precision."""
    if metric not in METRIC_LABEL:
        raise ValueError(f"metric must be one of {sorted(METRIC_LABEL)}, got {metric!r}")
    want = [int(x) for x in lengths.split(",") if x.strip()]
    gt, _, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    # One denominator for every line and every backdrop bar in the grid: the runs every compared model
    # predicted on, the same set eval_model.py scores the tables with.
    runs = shared_rawbases(BENCHMARKS["hla1_pxd6939"])
    facets = select_facets(alleles, gt, runs)

    lab, sample_hla, binders = load_attribution(facets, gt, runs)
    spectra = {
        key: ds.scored_spectra(ds.load_top_beam(MODEL_PRED_DIRS[key]), lab, runs)
        for key in panel_models(deleaked=deleaked)
    }
    logger.info(
        f"populated {len(spectra)} models over {len(runs)} shared runs from the "
        f"{'deleaked' if deleaked else 'full'} eval tables"
    )

    # Publication geometry: the figure is authored at the Springer text measure and each facet is split in
    # half -- reference motif on top, metric below. The outer grid comes from the shared toolkit (fonts, dpi,
    # palette); each facet's two axes come from a subgridspec of its outer cell, so the logo sits tight against
    # its OWN panel while the toolkit's hspace keeps neighbouring facets apart.
    fig_w = width_in or plot_settings.preset_sizes[width_preset] / 25.4
    rows = facet_rows(facets, layout, max(1, int(fig_w // MIN_CELL_WIDTH_IN)))
    # Nature allows 170 mm of figure height so a legend still fits on the page. A tall atlas is split into
    # stacks rather than placed oversized and scaled down during assembly, because scaling a 6 pt label
    # takes it under the 5 pt floor. This is the treatment the species atlases already had.
    max_rows = max(1, int((plot_settings.max_figure_height_mm / 25.4 - FOOTER_IN) // FACET_HEIGHT_IN))
    stacks = [rows[i : i + max_rows] for i in range(0, len(rows), max_rows)]

    # One shared bits ceiling across facets, from the data: `plot_logo` defaults to 4.4 bits, which on
    # I/L-folded class-I matrices leaves half a band empty. Uniform so glyph heights stay comparable, and
    # computed once so it does not drift between stacks of the same atlas.
    infos = {a: reference_information_matrix(_hla(a), REF_DIR) for a in facets}
    logo_ylim = np.ceil(max(float(info.sum(axis=1).max()) for info in infos.values()) * 2) / 2

    out_dir.mkdir(parents=True, exist_ok=True)
    basename = (name or f"pxd6939_hla1_allele_length_{metric}") + suffix

    for index, stack in enumerate(stacks, start=1):
        nrow, ncol = len(stack), max(len(r) for r in stack)
        fig_h = nrow * FACET_HEIGHT_IN + FOOTER_IN
        fig, axm = panel_figure(
            nrows=nrow,
            ncols=ncol,
            figsize=(fig_w, fig_h),
            gridspec_kwargs={"hspace": 0.35, "wspace": 0.28},
        )
        backdrop_fs = 4.5 if fig_w < TEXT_WIDTH_IN else 5.5
        logger.info(f"figure {fig_w:.2f} x {fig_h:.2f} in ({nrow}x{ncol} facets, {fig_w / ncol:.2f} in per cell)")

        for row in stack:
            for col in range(ncol):
                if col >= len(row):
                    axm.next().set_visible(False)  # ragged locus row
                    continue
                allele = row[col]
                outer = axm.next()
                # hspace is a fraction of the mean cell height, so a small value here keeps the motif
                # sitting directly on its own panel while the outer grid still separates neighbours.
                inner = outer.get_subplotspec().subgridspec(
                    2, 1, height_ratios=[LOGO_SHARE, 1 - LOGO_SHARE], hspace=0.04
                )
                outer.remove()
                ax_logo, ax = stylize(fig.add_subplot(inner[0])), stylize(fig.add_subplot(inner[1]))
                mask = allele_mask(lab, binders, allele, sample_hla)
                counts = lab.loc[mask, "nAA"].value_counts().reindex(want, fill_value=0)

                draw_reference_logo(
                    ax_logo, infos[allele], logo_ylim, f"{allele}  (n={int(counts.sum()):,})", show_ylabel=(col == 0)
                )

                count_backdrop(ax, counts.to_numpy(), fontsize=backdrop_fs)
                # AlphaNovo paints last: the top models sit within a couple of points of each other here,
                # so whichever goes down first is the one that disappears under the others.
                for key in draw_order(spectra):
                    sub = spectra[key]
                    d = ds.per_length(sub[allele_mask(sub, binders, allele, sample_hla)], want)
                    ax.plot(
                        range(len(want)),
                        d.set_index("nAA")[metric].reindex(want),
                        color=model_color(key),
                        linewidth=plot_settings.linewidths["large"],
                    )
                ax.set_xticks(range(len(want)), [str(v) for v in want])
                ax.set_ylim(0, 1)
                ax.set_yticks([0, 0.5, 1.0])
                ax.tick_params(labelsize=plot_settings.axes["tick_size"], labelleft=(col == 0))
                ax.grid(axis="y", color="#dddddd", linewidth=plot_settings.linewidths["small"], zorder=0)
                if col == 0:
                    ax.set_ylabel(METRIC_LABEL[metric], fontsize=plot_settings.axes["label_size"])
                logger.info(f"{allele}: {int(counts.sum()):,} labelled spectra attributed")

        # The toolkit builds the figure with constrained_layout, which ignores manual margins but DOES
        # reserve space for suplabels.
        fig.supxlabel("peptide length (aa)", fontsize=plot_settings.axes["label_size"])

        # Only a split atlas carries a stack number, so an atlas that already fits keeps its filename.
        stem = basename if len(stacks) == 1 else f"{basename}_stack{index}"
        for ext in ("pdf", "png"):
            fig.savefig(out_dir / f"{stem}.{ext}", dpi=plot_settings.resolution["dpi"])
        plt.close(fig)
        print(
            f"saved {stem}.{{pdf,png}} to {out_dir} ({sum(len(r) for r in stack)} alleles, {fig_w:.2f}x{fig_h:.2f} in)"
        )

    # The legend is a separate artifact so it can be placed independently during assembly; canonical order
    # (AlphaNovo first) regardless of the draw order that layers it last.
    legend = save_legend_panel([k for k in MODEL_ORDER if k in spectra], f"pxd6939_hla1_allele_length_legend{suffix}")
    print(f"saved {legend.stem}.{{pdf,png}} to {legend.parent}")


if __name__ == "__main__":
    app()
