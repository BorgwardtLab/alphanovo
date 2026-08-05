"""PXD006939 HLA-II relative peptide binding motif: search-recovered ligands (up) vs de novo (down).

The class-II counterpart of ``hla_1/make_pxd6939_hla1_motif_mirror.py``, and the same controlled comparison:
the upper logo is the search-recovered peptides NetMHCIIpan assigns to the allele, the lower one is AlphaNovo's
prediction on the *same PSMs*, so a difference is the model's sequencing rather than a different population.

Class II differs from class I in a way the plot has to state rather than hide. Its groove is open at both ends:
ligands are ragged 9-25mers that share a 9-mer binding core, and only that core sits in the pocket. Both logos
are therefore drawn on the NetMHCIIpan core register, not on the peptide, and the panel is marked as an open
groove -- a bare 1-9 axis would imply a closed class-I-style pocket that begins at P1 and ends at P9.

The motif is therefore *relative*: P1..P9 number the predicted core, not the ligand. Core P1 can be the fourth
residue of a 17mer, and the same allele's ligands place it at different offsets. Class I is the opposite case --
its 9mer register is the whole peptide -- so only this figure carries the qualifier.

Two restrictions follow from working on cores, and both are reported per facet:

* A peptide only has a core for an allele NetMHCIIpan calls a binder (``%Rank_EL <= 5``), so the lower logo
  covers the subset of those PSMs whose prediction is also an allele binder.
* Cores are read from the materialized ``nmii_cores.parquet``; a prediction absent from it has no register to
  align on and is dropped rather than guessed at.

``--deleaked`` redraws the same mirror on the train/test-deleaked ground truth: the peptides absent from
every training-sequence list, i.e. the only subset on which "de novo" means inferred rather than recalled.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --deleaked
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --alleles ALL \\
        --width-in 10.4 --name pxd6939_hla2_motif_mirror_all
"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, stylize
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo
from experiments.immunopeptidomics.shared.motifs import cores_to_heights
from experiments.immunopeptidomics.shared.panel_style import MODEL_DISPLAY, PANELS_DIR, apply_panel_style

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_bench"
CORES = f"{BENCH}/nmii_cores.parquet"
PRED_DIR = f"{BENCH}/predictions"
GT_SET, DENOVO = "GT", "alphanovo"
BINDER_RANK = 5.0
FACET_HEIGHT_IN = 1.40
FOOTER_IN = 0.42
MIN_CELL_WIDTH_IN = 1.25
MAX_ROWS = 4  # ceiling on grid rows, so facets stay near-square instead of page-wide bands

app = typer.Typer(add_completion=False, help=__doc__)


def core_lookup(cores: pd.DataFrame, allele: str, subset: str) -> dict[str, str]:
    """Peptide -> NetMHCIIpan 9-mer core for one allele and one sequence set, binders only."""
    d = cores[(cores["allele"] == allele) & (cores["set"] == subset) & (cores["rank_el"] <= BINDER_RANK)]
    return dict(zip(d["peptide"].astype(str), d["core"].astype(str), strict=True))


def mirror_cores(
    gt: pd.DataFrame, preds: pd.DataFrame, cores: pd.DataFrame, allele: str
) -> tuple[list[str], list[str]]:
    """Search-recovered and de novo binding cores for one allele, over the same PSMs.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(search_recovered, de_novo)`` cores. The GT side defines the PSM population; the de novo side is
        that population's predictions that NetMHCIIpan also assigns to the allele.
    """
    gt_cores = core_lookup(cores, allele, GT_SET)
    dn_cores = core_lookup(cores, allele, DENOVO)
    attributed = gt[gt["peptide_unmod"].isin(gt_cores)]
    joined = attributed.merge(preds[["rawbase", "scan", "pep_pred"]], on=["rawbase", "scan"], how="left")
    return (
        [gt_cores[p] for p in attributed["peptide_unmod"]],
        [dn_cores[p] for p in joined["pep_pred"].dropna() if p in dn_cores],
    )


def load_inputs(gt: str) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Labelled spectra, de novo predictions and the NetMHCIIpan core table.

    Parameters
    ----------
    gt : str
        Ground-truth parquet holding the labelled spectra.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Labelled spectra, top-beam de novo predictions and the NetMHCIIpan core table.
    """
    labelled = pd.read_parquet(gt).drop_duplicates(["rawbase", "scan"])
    return labelled, ds.load_top_beam(PRED_DIR), pd.read_parquet(CORES)


def best_powered_allele(cores: pd.DataFrame) -> str:
    """Allele with the most search-recovered binding cores, chosen from the data rather than hardcoded."""
    powered = cores[(cores["set"] == GT_SET) & (cores["rank_el"] <= BINDER_RANK)].groupby("allele").size()
    best = str(powered.idxmax())
    logger.info(f"most {GT_SET} cores: {best} ({int(powered.max()):,})")
    return best


def top_allele_mirror(gt: str = BENCHMARKS["hla2_pxd6939"].gt) -> tuple[str, list[str], list[str]]:
    """``(allele, search_recovered, de_novo)`` cores for the best-powered allele, for use as a single panel.

    Parameters
    ----------
    gt : str
        Ground-truth parquet; defaults to the full one for sibling modules that render only that variant.

    Returns
    -------
    tuple[str, list[str], list[str]]
        Allele, its search-recovered binding cores and the de novo cores over the same PSMs.
    """
    labelled, preds, cores = load_inputs(gt)
    allele = best_powered_allele(cores)
    up, down = mirror_cores(labelled, preds, cores, allele)
    return allele, up, down


@app.command()
def main(  # noqa: PLR0913
    alleles: str = typer.Option(
        "", "--alleles", help="Comma-separated alleles, or 'ALL'. Empty picks the single best-powered allele."
    ),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla2_motif_mirror", "--name", help="Output basename."),
    width_preset: str = typer.Option("0.5", "--width-preset", help="Fraction of the 372 pt text measure."),
    width_in: float = typer.Option(0.0, "--width-in", help="Explicit width in inches; overrides the preset."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the class-II search-recovered vs de novo core mirror, one facet per allele."""
    apply_panel_style()
    gt_parquet, _, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    out_name = f"{name}{suffix}"
    gt, preds, cores = load_inputs(gt_parquet)

    available = sorted(cores.loc[cores["set"] == GT_SET, "allele"].unique())
    if alleles.strip().upper() == "ALL":
        facets = available
    elif alleles.strip():
        facets = [a.strip() for a in alleles.split(",") if a.strip()]
        if missing := [a for a in facets if a not in set(available)]:
            raise ValueError(f"no {GT_SET} cores for {missing} in {CORES}")
    else:
        facets = [best_powered_allele(cores)]

    seqs = {a: mirror_cores(gt, preds, cores, a) for a in facets}
    peak = max(float(cores_to_heights(side)[0].sum(axis=1).max()) for pair in seqs.values() for side in pair if side)
    logo_ylim = np.ceil(peak * 2) / 2

    fig_w = width_in or plot_settings.preset_sizes[width_preset] / 25.4
    # A facet narrower than this cannot hold a 9-glyph core logo plus its flank marks legibly.
    max_cols = max(1, int(fig_w // MIN_CELL_WIDTH_IN))
    # Not `best_grid`: it minimises empty cells, and 14 alleles factor exactly as 7x2, so it returns a
    # two-column strip whose facets each span half the page and read as letterboxed bands. Capping the row
    # count keeps them near-square at the cost of a couple of blank cells.
    ncol = min(max_cols, -(-len(facets) // MAX_ROWS))
    nrow = -(-len(facets) // ncol)
    fig_h = nrow * FACET_HEIGHT_IN + FOOTER_IN
    fig, axm = create_figure(
        nrows=nrow, ncols=ncol, figsize=(fig_w, fig_h), gridspec_kwargs={"hspace": 0.55, "wspace": 0.24}
    )

    for i in range(nrow * ncol):
        ax = stylize(axm.next())
        if i >= len(facets):
            ax.set_visible(False)
            continue
        allele = facets[i]
        up, down = seqs[allele]
        stats = draw_mirror_logo(
            ax, up, down, open_groove=True, ylim=logo_ylim, tick_fs=plot_settings.axes["tick_size"]
        )
        ax.set_title(
            # Latin Modern Roman has no U+03C1, so rho renders through mathtext.
            f"{allele}   $\\rho$={stats['similarity']:.2f}\nn={int(stats['n_up']):,} / {int(stats['n_down']):,}",
            fontsize=plot_settings.axes["label_size"],
            pad=2,
        )
        if i % ncol == 0:
            ax.set_ylabel(
                f"bits\nsearch $\\uparrow$ / {MODEL_DISPLAY[DENOVO]} $\\downarrow$",
                fontsize=plot_settings.axes["label_size"],
            )
        logger.info(
            f"{allele}: search={int(stats['n_up']):,} de novo={int(stats['n_down']):,} rho={stats['similarity']:.3f}"
        )

    fig.supxlabel("relative binding-core position", fontsize=plot_settings.axes["label_size"])

    out_dir.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(out_dir / f"{out_name}.{ext}", dpi=plot_settings.resolution["dpi"])
    plt.close(fig)
    print(f"saved {out_name}.{{pdf,png}} to {out_dir} ({len(facets)} alleles, {fig_w:.2f}x{fig_h:.2f} in)")


if __name__ == "__main__":
    app()
