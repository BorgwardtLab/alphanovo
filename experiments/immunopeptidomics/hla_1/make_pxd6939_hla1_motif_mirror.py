"""PXD006939 HLA-I allele motif mirror: search-recovered ligands (up) vs AlphaNovo de novo (down).

The comparison every other panel implies but none of them shows: on the *same spectra*, does de novo
sequencing reproduce the allele's binding motif? The upper logo is the search-recovered peptides NetMHCpan-4.2
assigns to the allele (``%Rank_EL <= 2`` on a sample that carries it, from
``materialize_hla1_gt_allele_binders.py``); the lower logo is AlphaNovo's own prediction on those very PSMs.

Same PSMs on both sides is what makes it a controlled comparison rather than two motifs from two populations:
any difference is the model's sequencing, not a different set of spectra or a different allele attribution.

Restricted to 9-mers on both sides. A sequence logo needs one register, class-I ligands are 8-11mers, and the
9-mer is both the dominant length and the register the NetMHCpan reference matrices are defined on. The lower
logo therefore counts only PSMs where AlphaNovo also produced a 9-mer, so its n is smaller than the upper
one's; both are reported per facet.

Both sides are I/L-merged (``eval.il``, I->L) because the masses are indistinguishable, so an I/L difference
would be a spurious motif difference.

``--deleaked`` renders the same mirror on the train/test-deleaked ground truth, which keeps only GT peptides
absent from every training-sequence list: the only subset on which "de novo" means inferred rather than
recalled. Output basenames gain a ``_deleaked`` suffix.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --alleles ALL \\
        --name pxd6939_hla1_motif_mirror_all35
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --deleaked
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, stylize
from experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_allele_length_recall import allele_mask, facet_rows
from experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders import sample_alleles
from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import (
    GT_ALLELE_BINDERS,
    GT_PARQUET,
    MODEL_PRED_DIRS,
)
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import variant
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo
from experiments.immunopeptidomics.shared.motifs import cores_to_heights
from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY, PANELS_DIR, apply_panel_style

CORE_LEN = 9
DENOVO = "alphanovo"
TEXT_WIDTH_IN = plot_settings.preset_sizes["1"] / 25.4
FACET_HEIGHT_IN = 1.30
FOOTER_IN = 0.42
MIN_CELL_WIDTH_IN = 1.15

app = typer.Typer(add_completion=False, help=__doc__)


def mirror_sequences(
    lab: pd.DataFrame, preds: pd.DataFrame, binders: pd.DataFrame, allele: str, genotypes: dict[str, list[str]]
) -> tuple[list[str], list[str]]:
    """Search-recovered and de novo 9-mers for one allele, over the same PSMs.

    Parameters
    ----------
    lab : pd.DataFrame
        Labelled spectra from :func:`denovo_spectra.load_labels`.
    preds : pd.DataFrame
        Top-beam de novo predictions from :func:`denovo_spectra.load_top_beam`.
    binders : pd.DataFrame
        Per-allele GT binder membership (``allele``, ``peptide``).
    allele : str
        Allele to attribute on.
    genotypes : dict[str, list[str]]
        Sample -> alleles it carries.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(search_recovered, de_novo)``. The second is the model's prediction on the same spectra, keeping
        only 9-mers so both stack on one register.
    """
    attributed = lab[allele_mask(lab, binders, allele, genotypes) & (lab["nAA"] == CORE_LEN)]
    joined = attributed.merge(preds[["rawbase", "scan", "pep_pred"]], on=["rawbase", "scan"], how="left")
    joined["pep_pred"] = joined["pep_pred"].fillna("")
    return (
        attributed["pep_gt"].tolist(),
        joined.loc[joined["pep_pred"].str.len() == CORE_LEN, "pep_pred"].tolist(),
    )


def load_inputs(gt: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Labelled spectra, de novo predictions, per-allele binder membership and sample genotypes.

    Parameters
    ----------
    gt : str
        Ground-truth parquet the labelled spectra and the sample genotypes come from, full or deleaked.
    """
    lab = ds.load_labels(gt)
    genotypes = sample_alleles(pd.read_parquet(gt, columns=["sample", "hla"]).drop_duplicates())
    return lab, ds.load_top_beam(MODEL_PRED_DIRS[DENOVO]), pd.read_parquet(GT_ALLELE_BINDERS), genotypes


def best_powered_allele(
    lab: pd.DataFrame, binders: pd.DataFrame, genotypes: dict[str, list[str]], available: list[str]
) -> str:
    """Allele with the most attributed 9-mer PSMs.

    Chosen from the data rather than hardcoded, so the illustrative facet cannot drift out of date when the
    ground truth or the binder attribution is rebuilt.
    """
    powered = {a: int((allele_mask(lab, binders, a, genotypes) & (lab["nAA"] == CORE_LEN)).sum()) for a in available}
    best = max(powered, key=lambda a: powered[a])
    logger.info(f"most 9-mer PSMs: {best} ({powered[best]:,})")
    return best


def top_allele_mirror(gt: str = GT_PARQUET) -> tuple[str, list[str], list[str]]:
    """``(allele, search_recovered, de_novo)`` for the best-powered allele, for use as a single panel.

    The composite length figure shows this as its motif panel; the standalone script here renders the same
    thing plus the full per-allele grid.

    Parameters
    ----------
    gt : str
        Ground-truth parquet to draw the search side from; defaults to the full one.
    """
    lab, preds, binders, genotypes = load_inputs(gt)
    allele = best_powered_allele(lab, binders, genotypes, sorted(set(binders["allele"])))
    up, down = mirror_sequences(lab, preds, binders, allele, genotypes)
    return allele, up, down


@app.command()
def main(  # noqa: PLR0913
    alleles: str = typer.Option(
        "", "--alleles", help="Comma-separated alleles, or 'ALL'. Empty picks the single best-powered allele."
    ),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla1_motif_mirror", "--name", help="Output basename."),
    width_preset: str = typer.Option("0.5", "--width-preset", help="Fraction of the 372 pt text measure."),
    width_in: float = typer.Option(0.0, "--width-in", help="Explicit width in inches; overrides the preset."),
    layout: str = typer.Option("locus", "--layout", help="'locus' stacks A/B/C per row; 'compact' packs square."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the search-recovered vs de novo motif mirror, one facet per allele."""
    apply_panel_style()
    gt, _, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    lab, preds, binders, genotypes = load_inputs(gt)

    available = sorted(set(binders["allele"]))
    if alleles.strip().upper() == "ALL":
        facets = available
    elif alleles.strip():
        facets = [a.strip() for a in alleles.split(",") if a.strip()]
        if missing := [a for a in facets if a not in set(available)]:
            raise ValueError(f"no binder membership for {missing} in {GT_ALLELE_BINDERS}")
    else:
        facets = [best_powered_allele(lab, binders, genotypes, available)]

    fig_w = width_in or plot_settings.preset_sizes[width_preset] / 25.4
    rows = facet_rows(facets, layout, max(1, int(fig_w // MIN_CELL_WIDTH_IN)))
    nrow, ncol = len(rows), max(len(r) for r in rows)
    fig_h = nrow * FACET_HEIGHT_IN + FOOTER_IN
    fig, axm = create_figure(
        nrows=nrow, ncols=ncol, figsize=(fig_w, fig_h), gridspec_kwargs={"hspace": 0.45, "wspace": 0.24}
    )

    # Sequences first, so the bits ceiling comes from the data: class-I motifs are anchor-dominated and peak
    # near 2-3 bits, where `draw_mirror_logo`'s 4.4 default leaves half of every facet empty. One shared
    # ceiling keeps glyph heights comparable across alleles.
    seqs = {a: mirror_sequences(lab, preds, binders, a, genotypes) for a in facets}
    peak = max(float(cores_to_heights(side)[0].sum(axis=1).max()) for pair in seqs.values() for side in pair if side)
    logo_ylim = np.ceil(peak * 2) / 2

    for row in rows:
        for col in range(ncol):
            ax = stylize(axm.next())
            if col >= len(row):
                ax.set_visible(False)
                continue
            allele = row[col]
            up, down = seqs[allele]
            stats = draw_mirror_logo(ax, up, down, ylim=logo_ylim, tick_fs=plot_settings.axes["tick_size"])
            ax.set_title(
                # Latin Modern Roman has no U+03C1, so rho renders through mathtext.
                f"{allele}   $\\rho$={stats['similarity']:.2f}\nn={int(stats['n_up']):,} / {int(stats['n_down']):,}",
                fontsize=plot_settings.axes["label_size"],
                pad=2,
            )
            if col == 0:
                # Provenance lives on the y axis, not in a figure-level caption: with constrained_layout a
                # caption above the grid lands on the first row's titles.
                ax.set_ylabel(
                    f"bits\nsearch $\\uparrow$ / {MODEL_DISPLAY[DENOVO]} $\\downarrow$",
                    fontsize=plot_settings.axes["label_size"],
                )
            logger.info(
                f"{allele}: search={int(stats['n_up']):,} de novo={int(stats['n_down']):,} "
                f"rho={stats['similarity']:.3f}"
            )

    fig.supxlabel("peptide position", fontsize=plot_settings.axes["label_size"])

    out_dir.mkdir(parents=True, exist_ok=True)
    basename = f"{name}{suffix}"
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{basename}.{ext}", dpi=plot_settings.resolution["dpi"])
    plt.close(fig)
    print(f"saved {basename}.{{pdf,png}} to {out_dir} ({len(facets)} alleles, {fig_w:.2f}x{fig_h:.2f} in)")


if __name__ == "__main__":
    app()
