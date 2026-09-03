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

``--deleaked`` renders the same mirror on the strict MetaPTCM v0.8.3 construction-time holdout. Output
basenames gain a ``_deleaked`` suffix.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --alleles ALL \\
        --layout compact --width-in 7.2 --name pxd6939_hla1_motif_mirror_all
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --deleaked
"""

from pathlib import Path

import matplotlib.pyplot as plt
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
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.panel_style import (
    MODEL_DISPLAY,
    PANELS_DIR,
    apply_panel_style,
    height_stacks,
    save_figure_formats,
)

CORE_LEN = 9
DENOVO = "alphanovo"
TEXT_WIDTH_IN = plot_settings.preset_sizes["double"] / 25.4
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
    is_core = lab["nAA"] == CORE_LEN
    powered = {a: int((allele_mask(lab, binders, a, genotypes) & is_core).sum()) for a in available}
    best = max(powered, key=lambda a: powered[a])
    logger.info(f"most 9-mer PSMs: {best} ({powered[best]:,})")
    return best


def top_locus_mirrors(
    gt: str = GT_PARQUET,
) -> dict[str, tuple[str, list[str], list[str]]]:
    """Best-powered HLA-A, HLA-B, and HLA-C mirrors for one ground-truth variant.

    Parameters
    ----------
    gt : str
        Ground-truth parquet to draw the search side from.

    Returns
    -------
    dict[str, tuple[str, list[str], list[str]]]
        Locus key to allele, search-recovered 9-mers, and AlphaNovo 9-mers over the same PSMs.
    """
    lab, preds, binders, genotypes = load_inputs(gt)
    available = sorted(set(binders["allele"]))
    mirrors = {}
    for locus in ("A", "B", "C"):
        candidates = [allele for allele in available if allele.startswith(f"{locus}*")]
        if not candidates:
            raise ValueError(f"no HLA-{locus} binder membership in {GT_ALLELE_BINDERS}")
        allele = best_powered_allele(lab, binders, genotypes, candidates)
        up, down = mirror_sequences(lab, preds, binders, allele, genotypes)
        mirrors[locus] = (allele, up, down)
    return mirrors


@app.command()
def main(  # noqa: PLR0913
    alleles: str = typer.Option(
        "", "--alleles", help="Comma-separated alleles, or 'ALL'. Empty picks the single best-powered allele."
    ),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla1_motif_mirror", "--name", help="Output basename."),
    width_preset: str = typer.Option(
        "single", "--width-preset", help="Nature column width: 'single', 'one_and_half' or 'double'."
    ),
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
        known = set(available)
        if missing := [a for a in facets if a not in known]:
            raise ValueError(f"no binder membership for {missing} in {GT_ALLELE_BINDERS}")
    else:
        facets = [best_powered_allele(lab, binders, genotypes, available)]

    fig_w = width_in or plot_settings.preset_sizes[width_preset] / 25.4
    rows = facet_rows(facets, layout, max(1, int(fig_w // MIN_CELL_WIDTH_IN)))
    # Nature allows 170 mm of figure height so a legend still fits on the page. A tall atlas is split into
    # stacks rather than placed oversized and scaled down during assembly, because scaling a 6 pt label takes
    # it under the 5 pt floor. Rows -- not alleles -- are the unit, so a ragged locus row stays intact.
    stacks = height_stacks(rows, FACET_HEIGHT_IN, 1, extra_in=FOOTER_IN)

    # Sequences first, so the bits ceiling comes from the data: class-I motifs are anchor-dominated and peak
    # near 2-3 bits, where `draw_mirror_logo`'s 4.4 default leaves half of every facet empty. One shared
    # ceiling keeps glyph heights comparable across alleles, and computing it over every facet stops it from
    # drifting between stacks of the same atlas.
    seqs = {a: mirror_sequences(lab, preds, binders, a, genotypes) for a in facets}
    logo_ylim = shared_mirror_ylim(seqs.values())

    basename = f"{name}{suffix}"

    for index, stack in enumerate(stacks, start=1):
        nrow, ncol = len(stack), max(len(r) for r in stack)
        fig_h = nrow * FACET_HEIGHT_IN + FOOTER_IN
        fig, axm = create_figure(
            nrows=nrow, ncols=ncol, figsize=(fig_w, fig_h), gridspec_kwargs={"hspace": 0.45, "wspace": 0.24}
        )

        for row in stack:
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
                    f"{allele}   $\\rho$={stats['similarity']:.2f}\n"
                    f"PSMs={int(stats['n_up']):,} / {int(stats['n_down']):,}",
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

        # Only a split atlas carries a stack number, so an atlas that already fits keeps its filename.
        stem = basename if len(stacks) == 1 else f"{basename}_stack{index}"
        save_figure_formats(
            fig,
            out_dir,
            stem,
            savefig_kwargs={"dpi": plot_settings.resolution["dpi"]},
        )
        plt.close(fig)
        n_facets = sum(len(r) for r in stack)
        print(f"saved {stem}.{{pdf,png}} to {out_dir} ({n_facets} alleles, {fig_w:.2f}x{fig_h:.2f} in)")


if __name__ == "__main__":
    app()
