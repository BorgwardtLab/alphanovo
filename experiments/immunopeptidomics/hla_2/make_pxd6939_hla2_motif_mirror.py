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

``--deleaked`` redraws the same mirror on the strict MetaPTCM v0.8.3 construction-time holdout.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --deleaked
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --alleles ALL \\
        --width-in 7.2 --name pxd6939_hla2_motif_mirror_all
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, stylize
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant
from experiments.immunopeptidomics.shared.logo import draw_mirror_logo, shared_mirror_ylim
from experiments.immunopeptidomics.shared.panel_style import (
    MODEL_DISPLAY,
    PANELS_DIR,
    apply_panel_style,
    save_figure_formats,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_bench"
CORES = f"{BENCH}/nmii_cores.parquet"
PRED_DIR = BENCHMARKS["hla2_pxd6939"].pred_dirs["alphanovo"]
GT_SET, DENOVO = "GT", "alphanovo"
BINDER_RANK = 5.0
FACET_HEIGHT_IN = 1.40
FOOTER_IN = 0.42
MIN_CELL_WIDTH_IN = 1.25
MAX_ROWS = 4  # ceiling on grid rows, so facets stay near-square instead of page-wide bands
TOP_ALLELE_COUNT = 3
_CoreLookups = dict[tuple[str, str], dict[str, str]]

app = typer.Typer(add_completion=False, help=__doc__)


def _build_core_lookups(cores: pd.DataFrame, alleles: list[str]) -> _CoreLookups:
    """Index binder peptide cores by allele and sequence set in one table scan."""
    selected = cores.loc[
        cores["allele"].isin(alleles) & (cores["rank_el"] <= BINDER_RANK),
        ["allele", "set", "peptide", "core"],
    ]
    lookups: _CoreLookups = {}
    for (allele, subset), group in selected.groupby(["allele", "set"], sort=False):
        lookups[(str(allele), str(subset))] = dict(
            zip(group["peptide"].astype(str), group["core"].astype(str), strict=True)
        )
    return lookups


def _sample_alleles(gt: pd.DataFrame) -> pd.DataFrame:
    typing = gt.drop_duplicates("sample")[["sample", "dr"]].copy()
    typing["allele"] = typing["dr"].fillna("").astype(str).str.split(";")
    sample_alleles = typing.explode("allele")
    return sample_alleles.loc[sample_alleles["allele"] != "", ["sample", "allele"]]


def mirror_cores(
    gt: pd.DataFrame,
    preds: pd.DataFrame,
    core_lookups: _CoreLookups,
    allele: str,
) -> tuple[list[str], list[str]]:
    """Return search-recovered and de novo binding cores for one allele over the same PSMs.

    Parameters
    ----------
    gt : pandas.DataFrame
        Search-labelled spectra and their sample typing.
    preds : pandas.DataFrame
        Top-beam de novo predictions.
    core_lookups : dict
        Binder peptide-to-core mappings keyed by ``(allele, sequence_set)``.
    allele : str
        Typed DRB1 allele to attribute.

    Returns
    -------
    tuple[list[str], list[str]]
        ``(search_recovered, de_novo)`` cores. The search side defines the PSM population; the de novo side
        contains that population's predictions that NetMHCIIpan also assigns to the allele.
    """
    gt_cores = core_lookups.get((allele, GT_SET), {})
    dn_cores = core_lookups.get((allele, DENOVO), {})
    carriers = set(_sample_alleles(gt).loc[lambda frame: frame["allele"] == allele, "sample"])
    attributed = gt[gt["sample"].isin(carriers) & gt["peptide_unmod"].isin(gt_cores)]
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


def top_powered_alleles(
    gt: pd.DataFrame,
    cores: pd.DataFrame,
    count: int = TOP_ALLELE_COUNT,
) -> list[str]:
    """Return the most search-powered typed alleles in descending PSM order.

    Parameters
    ----------
    gt : pandas.DataFrame
        Full or deleaked labelled spectra.
    cores : pandas.DataFrame
        Materialized NetMHCIIpan core assignments.
    count : int, optional
        Maximum number of alleles to return.

    Returns
    -------
    list[str]
        Alleles ranked by attributed search-recovered binding-core PSM count.

    Raises
    ------
    ValueError
        If ``count`` is not positive or no typed allele has a binding-core PSM.
    """
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")

    binders = cores.loc[
        (cores["set"] == GT_SET) & (cores["rank_el"] <= BINDER_RANK),
        ["allele", "peptide"],
    ].drop_duplicates(["allele", "peptide"])
    psm_counts = (
        gt.dropna(subset=["sample", "peptide_unmod"])
        .assign(peptide=lambda frame: frame["peptide_unmod"].astype(str))
        .groupby(["sample", "peptide"])
        .size()
        .rename("n_psms")
        .reset_index()
    )
    powered = (
        _sample_alleles(gt)
        .merge(psm_counts, on="sample")
        .merge(binders, on=["allele", "peptide"], validate="many_to_one")
        .groupby("allele")["n_psms"]
        .sum()
        .sort_index()
        .sort_values(ascending=False, kind="stable")
    )
    selected = powered[powered > 0].head(count)
    if selected.empty:
        raise ValueError("no typed allele has a search-recovered binding-core PSM")
    logger.info(
        "top search-powered alleles: " + ", ".join(f"{allele} ({int(n_psms):,})" for allele, n_psms in selected.items())
    )
    return selected.index.tolist()


def top_allele_mirrors(
    gt: str = BENCHMARKS["hla2_pxd6939"].gt,
    *,
    count: int = TOP_ALLELE_COUNT,
) -> dict[str, tuple[list[str], list[str]]]:
    """Return open-core mirrors for the most search-powered typed alleles.

    Parameters
    ----------
    gt : str
        Ground-truth parquet; defaults to the full benchmark ground truth.
    count : int, optional
        Maximum number of alleles to return.

    Returns
    -------
    dict[str, tuple[list[str], list[str]]]
        Allele to ``(search_recovered, de_novo)`` predicted 9-mer binding cores,
        in descending search-powered PSM order.
    """
    labelled, predictions, cores = load_inputs(gt)
    alleles = top_powered_alleles(labelled, cores, count=count)
    core_lookups = _build_core_lookups(cores, alleles)
    return {allele: mirror_cores(labelled, predictions, core_lookups, allele) for allele in alleles}


@app.command()
def main(  # noqa: PLR0913
    alleles: str = typer.Option(
        "", "--alleles", help="Comma-separated alleles, or 'ALL'. Empty picks the three best-powered alleles."
    ),
    out_dir: Path = typer.Option(PANELS_DIR, "--out-dir", help="Directory for the rendered figure."),
    name: str = typer.Option("pxd6939_hla2_motif_mirror", "--name", help="Output basename."),
    width_preset: str = typer.Option(
        "single", "--width-preset", help="Nature column width: 'single', 'one_and_half' or 'double'."
    ),
    width_in: float = typer.Option(0.0, "--width-in", help="Explicit width in inches; overrides the preset."),
    *,
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the class-II search-recovered vs de novo core mirror, one facet per allele."""
    apply_panel_style()
    gt_parquet, _, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    out_name = f"{name}{suffix}"
    gt, preds, cores = load_inputs(gt_parquet)

    requested = alleles.strip()
    if requested:
        available = sorted(cores.loc[cores["set"] == GT_SET, "allele"].unique())
        if requested.upper() == "ALL":
            facets = available
        else:
            facets = [a.strip() for a in requested.split(",") if a.strip()]
            known = set(available)
            if missing := [a for a in facets if a not in known]:
                raise ValueError(f"no {GT_SET} cores for {missing} in {CORES}")
    else:
        facets = top_powered_alleles(gt, cores)

    core_lookups = _build_core_lookups(cores, facets)
    seqs = {a: mirror_cores(gt, preds, core_lookups, a) for a in facets}
    logo_ylim = shared_mirror_ylim(seqs.values())

    fig_w = width_in or plot_settings.preset_sizes[width_preset] / 25.4
    # A facet narrower than this cannot hold a 9-glyph core logo plus its flank marks legibly.
    max_cols = max(1, int(fig_w // MIN_CELL_WIDTH_IN))
    # Not `best_grid`: it minimises empty cells, and 14 alleles factor exactly as 7x2, so it returns a
    # two-column strip whose facets each span half the page and read as letterboxed bands. Capping the row
    # count keeps them near-square at the cost of a couple of blank cells. At --width-in 7.2 the resulting
    # 4x4 grid is 181.8 x 151.8 mm, inside Nature's 183 x 170 mm box, so this atlas needs no height stacks.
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
            f"{allele}   $\\rho$={stats['similarity']:.2f}\nPSMs={int(stats['n_up']):,} / {int(stats['n_down']):,}",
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

    fig.supxlabel(
        "← peptide continues · predicted 9-mer binding register · peptide continues →",
        fontsize=plot_settings.axes["label_size"],
    )

    save_figure_formats(
        fig,
        out_dir,
        out_name,
        savefig_kwargs={"dpi": plot_settings.resolution["dpi"]},
    )
    plt.close(fig)
    print(f"saved {out_name}.{{pdf,png}} to {out_dir} ({len(facets)} alleles, {fig_w:.2f}x{fig_h:.2f} in)")


if __name__ == "__main__":
    app()
