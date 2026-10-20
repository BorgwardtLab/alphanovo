"""PXD006939 HLA-I allele motif mirror: search-recovered ligands (up) vs AlphaNovo de novo (down).

The search cohort comprises genotype-compatible NetMHCpan-4.2 binders (``%Rank_EL <= 2``).
The rendered comparison retains only spectra with a valid nine-residue prediction on both sides.
Its retained fraction is relative to all eligible search nine-mers, not the model's output population.
Missing input evidence, absent predictions, abstentions, invalid predictions and wrong lengths are
reported separately in the population sidecar. A missing prediction never proves input availability.

Both sides fold I/L into one mass-bearing class before computing frequencies and similarity; the L
display glyph is cosmetic. Predictor-conditioned motif agreement establishes plausibility, not
independent sequencing correctness. Alleles are selected by search cohort size, never model performance.

``--deleaked`` renders the same mirror on the strict MetaPTCM v0.8.3 construction-time holdout. Output
basenames gain a ``_deleaked`` suffix.

    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror \\
        --cohort outputs/hla1_cohort.json --out-dir outputs/motif_staging
    uv run python -m experiments.immunopeptidomics.hla_1.make_pxd6939_hla1_motif_mirror --alleles ALL \\
        --cohort outputs/hla1_cohort.json --out-dir outputs/motif_staging \\
        --layout compact --width-in 7.2 --name pxd6939_hla1_motif_mirror_all

The frozen cohort and input spectrum manifest must already exist. ``--input-spectra`` accepts an
explicit parquet manifest for exploratory staging; it is labelled supplied evidence, not certification.
Set ``DENOVO_SPECTRA_CACHE`` to a staging directory to avoid writing shared caches.
"""

import json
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
)
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant
from experiments.immunopeptidomics.shared.input_evidence import cohort_labels, load_input_spectra
from experiments.immunopeptidomics.shared.logo import (
    draw_mirror_logo,
    set_mirror_population_title,
    shared_mirror_ylim,
    style_axes,
)
from experiments.immunopeptidomics.shared.motifs import MirrorPopulation, join_mirror_predictions
from experiments.immunopeptidomics.shared.panel_style import (
    PANELS_DIR,
    apply_panel_style,
    compact_facet_rows,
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
    """Return independently retained search/prediction nine-mers, not a paired population.

    Use :func:`mirror_population` for same-spectrum lists and filtering denominators.
    """
    population = mirror_population(lab, preds, binders, allele, genotypes)
    return population.search, population.prediction


def mirror_population(  # noqa: PLR0913 - reference, prediction, genotype and input evidence are separate populations
    lab: pd.DataFrame,
    preds: pd.DataFrame,
    binders: pd.DataFrame,
    allele: str,
    genotypes: dict[str, list[str]],
    *,
    input_spectra: pd.DataFrame | None = None,
) -> MirrorPopulation:
    """Return independently retained and strictly paired motifs with exclusion counts."""
    reference = lab[allele_mask(lab, binders, allele, genotypes)]
    attributed = reference[reference["nAA"] == CORE_LEN]
    joined, counts = join_mirror_predictions(attributed, preds, input_spectra)
    usable = joined["prediction_usable"]
    right_length = joined["pep_pred"].fillna("").str.len().eq(CORE_LEN)
    retained = usable & right_length
    counts.update(
        {
            "n_reference": len(reference),
            "n_search_wrong_length": len(reference) - len(attributed),
            "n_prediction_wrong_length": int((usable & ~right_length).sum()),
            "n_search": len(attributed),
            "n_prediction": int(retained.sum()),
            "n_paired": int(retained.sum()),
        }
    )
    predictions = joined.loc[retained, "pep_pred"].tolist()
    return MirrorPopulation(
        attributed["pep_gt"].tolist(),
        predictions,
        joined.loc[retained, "pep_gt"].tolist(),
        predictions,
        counts,
    )


def load_inputs(
    gt: str,
    *,
    cohort_rawbases: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, list[str]]]:
    """Labelled spectra, de novo predictions, per-allele binder membership and sample genotypes.

    Parameters
    ----------
    gt : str
        Ground-truth parquet the labelled spectra and the sample genotypes come from, full or deleaked.
    cohort_rawbases : set[str] or None
        Frozen declared runs; callers making comparative figures must supply this
        rather than selecting runs from available prediction outputs.
    """
    lab = ds.load_labels(gt)
    if cohort_rawbases is not None:
        lab = lab.loc[lab["rawbase"].isin(cohort_rawbases)].copy()
    genotypes = sample_alleles(pd.read_parquet(gt, columns=["sample", "hla"]).drop_duplicates())
    return (
        lab,
        ds.load_top_beam(
            BENCHMARKS["hla1_pxd6939"].pred_dirs[DENOVO],
            alphabet_contract=BENCHMARKS["hla1_pxd6939"].alphabet_contract(DENOVO),
        ),
        pd.read_parquet(GT_ALLELE_BINDERS),
        genotypes,
    )


def best_powered_allele(
    lab: pd.DataFrame, binders: pd.DataFrame, genotypes: dict[str, list[str]], available: list[str]
) -> str:
    """Return the allele with the most attributed search nine-mer PSMs."""
    is_core = lab["nAA"] == CORE_LEN
    powered = {a: int((allele_mask(lab, binders, a, genotypes) & is_core).sum()) for a in available}
    best = max(powered, key=lambda a: powered[a])
    logger.info(f"most 9-mer PSMs: {best} ({powered[best]:,})")
    return best


def top_locus_mirrors(
    gt: str = GT_PARQUET,
) -> dict[str, tuple[str, list[str], list[str]]]:
    """Return mirrors for the HLA-A, HLA-B and HLA-C alleles with most search PSMs.

    Parameters
    ----------
    gt : str
        Ground-truth parquet to draw the search side from.

    Returns
    -------
    dict[str, tuple[str, list[str], list[str]]]
        Locus key to allele and independently retained search/prediction nine-mers (not paired).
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
    cohort: Path | None = typer.Option(
        None, "--cohort", help="Frozen cohort JSON; defaults to the benchmark registry."
    ),
    input_spectra: Path | None = typer.Option(
        None, "--input-spectra", help="Independent parquet manifest of model inputs (rawbase, scan)."
    ),
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render the search-recovered vs de novo motif mirror, one facet per allele."""
    apply_panel_style()
    gt, _, suffix = variant("hla1_pxd6939", deleaked=deleaked)
    cohort = cohort or Path(BENCHMARKS["hla1_pxd6939"].cohort_path)
    scoped = cohort_labels(gt, cohort)
    lab, preds, binders, genotypes = load_inputs(gt, cohort_rawbases=set(scoped["rawbase"]))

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
    # Sequences first, so the bits ceiling comes from the data: class-I motifs are anchor-dominated and peak
    # near 2-3 bits, where `draw_mirror_logo`'s 4.4 default leaves half of every facet empty. One shared
    # ceiling keeps glyph heights comparable across alleles, and computing it over every facet stops it from
    # drifting between stacks of the same atlas.
    inputs = (
        pd.read_parquet(input_spectra)
        if input_spectra is not None
        else load_input_spectra(
            BENCHMARKS["hla1_pxd6939"].pred_dirs[DENOVO],
            gt,
            cohort,
        )
    )
    populations = {a: mirror_population(lab, preds, binders, a, genotypes, input_spectra=inputs) for a in facets}
    _save_motif_atlas(populations, fig_w, out_dir, f"{name}{suffix}", layout)


def _minimum_motif_cell_width(populations: dict[str, MirrorPopulation], ylim: float) -> float:
    """Measure title ink and the y-axis gutter before choosing facet columns."""
    probe, axis = plt.subplots()
    try:
        axis.set_yticks([-ylim, -ylim / 2, 0, ylim / 2, ylim])
        axis.set_yticklabels([f"{abs(value):.2f}" for value in (-ylim, -ylim / 2, 0, ylim / 2, ylim)])
        axis.set_ylabel("Bits", fontsize=plot_settings.axes["label_size"])
        style_axes(axis)
        widths = []
        for allele, population in populations.items():
            set_mirror_population_title(axis, allele, 1.0, population.counts)
            probe.canvas.draw()
            widths.append(axis.title.get_window_extent().width / probe.dpi)
        clearance = 2 * plot_settings.linewidths["large"] / 72
        gutter = axis.yaxis.get_tightbbox(probe.canvas.get_renderer()).width / probe.dpi
        return max(MIN_CELL_WIDTH_IN, max(widths) + gutter + clearance)
    finally:
        plt.close(probe)


def _save_motif_atlas(
    populations: dict[str, MirrorPopulation], fig_w: float, out_dir: Path, basename: str, layout: str
) -> None:
    """Export paired facets using measured title widths and bounded row stacks."""
    assert populations, "a motif atlas needs at least one allele"
    facets = list(populations)
    seqs = {a: (p.paired_search, p.paired_prediction) for a, p in populations.items()}
    scale_pairs = (
        seqs.values()
        if any(p.paired_search for p in populations.values())
        else ((p.search, p.prediction) for p in populations.values())
    )
    logo_ylim = shared_mirror_ylim(scale_pairs, isoleucine_as_leucine=True)
    cell_width = _minimum_motif_cell_width(populations, logo_ylim)
    rows = facet_rows(facets, layout, max(1, int(fig_w // cell_width)))
    stacks = height_stacks(rows, FACET_HEIGHT_IN, 1, extra_in=FOOTER_IN)

    out_dir.mkdir(parents=True, exist_ok=True)
    receipts = {}

    for index, stack in enumerate(stacks, start=1):
        nrow, ncol = len(stack), max(len(r) for r in stack)
        fig_h = nrow * FACET_HEIGHT_IN + FOOTER_IN
        fig, axm = create_figure(nrows=nrow, ncols=ncol, figsize=(fig_w, fig_h), gridspec_kwargs={"wspace": 0})
        compact_facet_rows(fig)
        fig.get_layout_engine().set(wspace=0, w_pad=plot_settings.linewidths["large"] / 72)

        for row in stack:
            for col in range(ncol):
                ax = stylize(axm.next())
                if col >= len(row):
                    ax.set_visible(False)
                    continue
                allele = row[col]
                up, down = seqs[allele]
                stats = draw_mirror_logo(
                    ax,
                    up,
                    down,
                    ylim=logo_ylim,
                    tick_fs=plot_settings.axes["tick_size"],
                    isoleucine_as_leucine=True,
                    population_counts=populations[allele].counts,
                )
                receipts[allele] = {
                    **populations[allele].counts,
                    "paired_similarity": stats["similarity"] if populations[allele].paired_search else None,
                }
                set_mirror_population_title(
                    ax,
                    allele,
                    stats["similarity"],
                    populations[allele].counts,
                )
                if col == 0:
                    ax.set_ylabel("Bits", fontsize=plot_settings.axes["label_size"])
                logger.info(
                    f"{allele}: search={int(stats['n_up']):,} de novo={int(stats['n_down']):,} "
                    f"rho={stats['similarity']:.3f}"
                )

        fig.supxlabel(
            "peptide position · predictor-conditioned plausibility, not correctness",
            fontsize=plot_settings.axes["label_size"],
        )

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
    (out_dir / f"{basename}_populations.json").write_text(json.dumps(receipts, indent=2) + "\n")


if __name__ == "__main__":
    app()
