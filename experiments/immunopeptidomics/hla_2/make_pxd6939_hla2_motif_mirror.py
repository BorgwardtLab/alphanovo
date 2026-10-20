"""PXD006939 HLA-II relative peptide binding motif: search-recovered ligands (up) vs de novo (down).

The upper and lower rendered logos use the same retained spectra, conditioned on a usable predicted
binding core on both sides. This is not the full search cohort: all filtering counts and retained
fractions are reported. Input availability requires a separate manifest, never prediction-row inference.

Class II differs from class I in a way the plot has to state rather than hide. Its groove is open at both ends:
ligands are ragged 9-25mers that share a 9-mer binding core, and only that core sits in the pocket. Both logos
are aligned on the NetMHCIIpan core register and retain three observed peptide residues on either side. The
flank stacks therefore show the measured lack of a strong motif outside the groove instead of representing
the open ends with symbols. Peptides shorter on one side are gap-padded; each position is estimated from the
residues observed there rather than treating a missing terminus as an amino acid.

The motif is therefore *relative*: core P1 can be the fourth residue of a 17mer, and the same allele's ligands
place it at different offsets. Class I is the opposite case -- its 9mer register is the whole peptide -- so
only this figure carries aligned flanks.

Core positions come from ``nmii_cores.parquet``. Missing predictions, invalid sequences, nonbinders,
missing cores and unalignable cores are counted rather than silently dropped. The paired subset is
predictor-conditioned: motif agreement establishes plausibility, not independent sequencing correctness.
Alleles are selected by search population size, never by observed model performance.

``--deleaked`` redraws the same mirror on the strict MetaPTCM v0.8.3 construction-time holdout.

    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror \\
        --cohort outputs/hla2_cohort.json --out-dir outputs/motif_staging
    uv run python -m experiments.immunopeptidomics.hla_2.make_pxd6939_hla2_motif_mirror --alleles ALL \\
        --cohort outputs/hla2_cohort.json --out-dir outputs/motif_staging \\
        --width-in 7.2 --name pxd6939_hla2_motif_mirror_all

The frozen cohort and input spectrum manifest must already exist. ``--input-spectra`` accepts an
explicit parquet manifest for exploratory staging; it is labelled supplied evidence, not certification.
Set ``DENOVO_SPECTRA_CACHE`` to a staging directory to avoid writing shared caches.
"""

import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.figures.defaults import plot_settings
from alphanovo.utils.figures.figure import create_figure, stylize
from experiments.immunopeptidomics.shared import denovo_spectra as ds
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS, variant
from experiments.immunopeptidomics.shared.input_evidence import cohort_labels, load_input_spectra
from experiments.immunopeptidomics.shared.logo import (
    draw_mirror_logo,
    set_mirror_population_title,
    shared_mirror_ylim,
)
from experiments.immunopeptidomics.shared.motifs import AMINO_ACIDS, MirrorPopulation, join_mirror_predictions
from experiments.immunopeptidomics.shared.panel_style import (
    PANELS_DIR,
    apply_panel_style,
    compact_facet_rows,
    height_stacks,
    save_figure_formats,
)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_bench"
CORES = os.environ.get("HLA_NMII_CORES", f"{BENCH}/nmii_cores.parquet")
PRED_DIR = BENCHMARKS["hla2_pxd6939"].pred_dirs["alphanovo"]
GT_SET, DENOVO = "GT", "alphanovo"
BINDER_RANK = 5.0
TOP_ALLELE_COUNT = 3
BINDING_CORE_LENGTH = 9
FLANK_RESIDUES = 3
ALIGNMENT_GAP = "-"
MOTIF_POSITION_LABELS = (
    *(f"-{position}" for position in range(FLANK_RESIDUES, 0, -1)),
    *(str(position) for position in range(1, BINDING_CORE_LENGTH + 1)),
    *(f"+{position}" for position in range(1, FLANK_RESIDUES + 1)),
)
FACET_HEIGHT_IN = 1.25
CONTEXT_LABEL_X_BY_ALLELE = {"DRB1*11:01": 15.0}
CONTEXT_LABEL_ALIGNMENT_BY_ALLELE = {"DRB1*11:01": "right"}
FOOTER_IN = 0.42
MIN_BINDING_CORE_WIDTH_IN = 1.15
MIN_CELL_WIDTH_IN = MIN_BINDING_CORE_WIDTH_IN * len(MOTIF_POSITION_LABELS) / BINDING_CORE_LENGTH
_CoreLookups = dict[tuple[str, str], dict[str, str]]

app = typer.Typer(add_completion=False, help=__doc__)


def _build_core_lookups(cores: pd.DataFrame, alleles: list[str]) -> _CoreLookups:
    """Index I/L-normalized cores, retaining nonbinder and missing-core evidence."""
    selected = cores.loc[cores["allele"].isin(alleles)]
    lookups: _CoreLookups = {}
    for row in selected.itertuples(index=False):
        peptide = str(row.peptide).replace("L", "I")
        core = str(row.core).replace("L", "I") if pd.notna(row.core) else ""
        subset = str(row.set)
        if pd.isna(row.rank_el):
            subset += ":unscored"
        elif row.rank_el > BINDER_RANK:
            subset += ":nonbinder"
        elif len(core) != BINDING_CORE_LENGTH or set(core) - set(AMINO_ACIDS):
            subset += ":missing_core"
        mapping = lookups.setdefault((str(row.allele), subset), {})
        if peptide in mapping and mapping[peptide] != core:
            raise ValueError(f"conflicting I/L-equivalent core assignments for {row.allele}: {peptide}")
        mapping[peptide] = core
    return lookups


def _aligned_core_window(peptide: str, core: str) -> str:
    peptide, core = peptide.replace("L", "I"), core.replace("L", "I")
    if len(core) != BINDING_CORE_LENGTH:
        raise ValueError(f"binding core must contain {BINDING_CORE_LENGTH} residues: {core!r}")
    core_start = peptide.find(core)
    if core_start < 0:
        raise ValueError(f"binding core {core!r} is absent from peptide {peptide!r}")
    if peptide.find(core, core_start + 1) >= 0:
        raise ValueError(f"binding core {core!r} occurs more than once in peptide {peptide!r}")
    window_start = core_start - FLANK_RESIDUES
    window_stop = core_start + BINDING_CORE_LENGTH + FLANK_RESIDUES
    return "".join(
        peptide[position] if 0 <= position < len(peptide) else ALIGNMENT_GAP
        for position in range(window_start, window_stop)
    )


def _sample_alleles(gt: pd.DataFrame) -> pd.DataFrame:
    typing = gt.drop_duplicates("sample")[["sample", "dr"]].copy()
    typing["allele"] = typing["dr"].fillna("").astype(str).str.split(";")
    sample_alleles = typing.explode("allele")
    return sample_alleles.loc[sample_alleles["allele"] != "", ["sample", "allele"]]


def mirror_sequences(
    gt: pd.DataFrame,
    preds: pd.DataFrame,
    core_lookups: _CoreLookups,
    allele: str,
) -> tuple[list[str], list[str]]:
    """Return independently retained aligned motifs, not a paired population.

    Use :func:`mirror_population` for controlled same-spectrum lists and counts.
    """
    population = mirror_population(gt, preds, core_lookups, allele)
    return population.search, population.prediction


def mirror_population(
    gt: pd.DataFrame,
    preds: pd.DataFrame,
    core_lookups: _CoreLookups,
    allele: str,
    *,
    input_spectra: pd.DataFrame | None = None,
) -> MirrorPopulation:
    """Return paired core-aligned windows and all predictor-conditioned exclusions.

    Unscored and nonbinder status are only available when the core table contains
    those rows; otherwise absence remains missing-core evidence.
    """
    gt_cores = core_lookups.get((allele, GT_SET), {})
    dn_cores = core_lookups.get((allele, DENOVO), {})
    carriers = set(_sample_alleles(gt).loc[lambda frame: frame["allele"] == allele, "sample"])
    reference = gt.loc[gt["sample"].isin(carriers)].copy()
    search_nonbinder = core_lookups.get((allele, f"{GT_SET}:nonbinder"), {})
    prediction_nonbinder = core_lookups.get((allele, f"{DENOVO}:nonbinder"), {})
    search_unscored = core_lookups.get((allele, f"{GT_SET}:unscored"), {})
    prediction_unscored = core_lookups.get((allele, f"{DENOVO}:unscored"), {})
    counts = {
        "n_reference": len(reference),
        "n_search_nonbinder": 0,
        "n_search_unscored": 0,
        "n_search_missing_core": 0,
        "n_search_unalignable_core": 0,
        "n_prediction_nonbinder": 0,
        "n_prediction_unscored": 0,
        "n_prediction_missing_core": 0,
        "n_prediction_unalignable_core": 0,
        "n_search_wrong_length": 0,
        "n_prediction_wrong_length": 0,
    }
    search_windows = []
    for reference_peptide in reference["peptide_unmod"]:
        peptide = str(reference_peptide).replace("L", "I")
        if len(peptide) < BINDING_CORE_LENGTH:
            counts["n_search_wrong_length"] += 1
            search_windows.append(None)
            continue
        if peptide not in gt_cores:
            reason = (
                "unscored"
                if peptide in search_unscored
                else "nonbinder"
                if peptide in search_nonbinder
                else "missing_core"
            )
            counts[f"n_search_{reason}"] += 1
            search_windows.append(None)
            continue
        try:
            search_windows.append(_aligned_core_window(peptide, gt_cores[peptide]))
        except ValueError:
            counts["n_search_unalignable_core"] += 1
            search_windows.append(None)
    reference["search_window"] = search_windows
    attributed = reference.loc[reference["search_window"].notna()]
    joined, prediction_counts = join_mirror_predictions(attributed, preds, input_spectra)
    counts.update(prediction_counts)
    paired_search, paired_prediction = [], []
    for row in joined.loc[joined["prediction_usable"]].itertuples(index=False):
        peptide = str(row.pep_pred).replace("L", "I")
        if len(peptide) < BINDING_CORE_LENGTH:
            counts["n_prediction_wrong_length"] += 1
            continue
        if peptide not in dn_cores:
            reason = (
                "unscored"
                if peptide in prediction_unscored
                else "nonbinder"
                if peptide in prediction_nonbinder
                else "missing_core"
            )
            counts[f"n_prediction_{reason}"] += 1
            continue
        try:
            window = _aligned_core_window(peptide, dn_cores[peptide])
        except ValueError:
            counts["n_prediction_unalignable_core"] += 1
            continue
        paired_search.append(row.search_window)
        paired_prediction.append(window)
    search = attributed["search_window"].tolist()
    counts.update(n_search=len(search), n_prediction=len(paired_prediction), n_paired=len(paired_prediction))
    return MirrorPopulation(search, paired_prediction, paired_search, paired_prediction, counts)


def load_inputs(
    gt: str,
    *,
    cohort_rawbases: set[str] | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Labelled spectra, de novo predictions and the NetMHCIIpan core table.

    Parameters
    ----------
    gt : str
        Ground-truth parquet holding the labelled spectra.
    cohort_rawbases : set[str] or None
        Frozen declared runs, not inferred from available predictions.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]
        Labelled spectra, top-beam de novo predictions and the NetMHCIIpan core table.
    """
    labelled = pd.read_parquet(gt).drop_duplicates(["rawbase", "scan"])
    if cohort_rawbases is not None:
        labelled = labelled.loc[labelled["rawbase"].isin(cohort_rawbases)].copy()
    predictions = ds.load_top_beam(
        PRED_DIR, alphabet_contract=BENCHMARKS["hla2_pxd6939"].alphabet_contract("alphanovo")
    )
    return labelled, predictions, pd.read_parquet(CORES)


def top_powered_alleles(
    gt: pd.DataFrame,
    cores: pd.DataFrame,
    count: int = TOP_ALLELE_COUNT,
) -> list[str]:
    """Rank typed alleles by attributed search binding-core PSM count.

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

    binders = (
        cores.loc[
            (cores["set"] == GT_SET) & (cores["rank_el"] <= BINDER_RANK) & cores["core"].notna(),
            ["allele", "peptide"],
        ]
        .assign(peptide=lambda frame: frame["peptide"].str.replace("L", "I", regex=False))
        .drop_duplicates(["allele", "peptide"])
    )
    psm_counts = (
        gt.dropna(subset=["sample", "peptide_unmod"])
        .assign(peptide=lambda frame: frame["peptide_unmod"].astype(str).str.replace("L", "I", regex=False))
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
    """Return core-aligned mirrors for typed alleles with the most search PSMs.

    Parameters
    ----------
    gt : str
        Ground-truth parquet; defaults to the full benchmark ground truth.
    count : int, optional
        Maximum number of alleles to return.

    Returns
    -------
    dict[str, tuple[list[str], list[str]]]
        Allele to independently retained search/prediction windows, not a paired population.
        Use :func:`top_allele_populations` for paired lists and all exclusion counts.
    """
    labelled, predictions, cores = load_inputs(gt)
    alleles = top_powered_alleles(labelled, cores, count=count)
    core_lookups = _build_core_lookups(cores, alleles)
    return {allele: mirror_sequences(labelled, predictions, core_lookups, allele) for allele in alleles}


def top_allele_populations(
    gt: str = BENCHMARKS["hla2_pxd6939"].gt,
    *,
    count: int = TOP_ALLELE_COUNT,
    input_spectra: pd.DataFrame | None = None,
    cohort_rawbases: set[str] | None = None,
) -> dict[str, MirrorPopulation]:
    """Return structured populations for alleles selected solely by search support."""
    labelled, predictions, cores = load_inputs(gt, cohort_rawbases=cohort_rawbases)
    alleles = top_powered_alleles(labelled, cores, count=count)
    lookups = _build_core_lookups(cores, alleles)
    return {
        allele: mirror_population(labelled, predictions, lookups, allele, input_spectra=input_spectra)
        for allele in alleles
    }


def _save_motif_atlas(populations: dict[str, MirrorPopulation], fig_w: float, out_dir: Path, out_name: str) -> None:
    """Export width-aware bounded stacks and one combined population receipt."""
    seqs = {a: (p.paired_search, p.paired_prediction) for a, p in populations.items()}
    scale_pairs = (
        seqs.values()
        if any(p.paired_search for p in populations.values())
        else ((p.search, p.prediction) for p in populations.values())
    )
    logo_ylim = shared_mirror_ylim(scale_pairs, isoleucine_as_leucine=True)
    receipts = {}

    facets = list(populations)
    # A facet narrower than this cannot hold a 15-glyph aligned logo legibly.
    max_cols = max(1, int(fig_w // MIN_CELL_WIDTH_IN))
    assert facets, "a motif atlas requires at least one allele"
    rows = [facets[start : start + max_cols] for start in range(0, len(facets), max_cols)]
    stacks = height_stacks(rows, FACET_HEIGHT_IN, 1, extra_in=FOOTER_IN)
    for index, stack in enumerate(stacks, start=1):
        nrow, ncol = len(stack), max(len(row) for row in stack)
        fig_h = nrow * FACET_HEIGHT_IN + FOOTER_IN
        fig, axm = create_figure(
            nrows=nrow,
            ncols=ncol,
            figsize=(fig_w, fig_h),
            gridspec_kwargs={"wspace": 0.24},
        )
        compact_facet_rows(fig)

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
                    open_groove=True,
                    core_start=FLANK_RESIDUES,
                    position_labels=MOTIF_POSITION_LABELS,
                    context_x=CONTEXT_LABEL_X_BY_ALLELE.get(allele),
                    context_alignment=CONTEXT_LABEL_ALIGNMENT_BY_ALLELE.get(allele, "center"),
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
            "Flanks ±3 · predicted core 1-9\nPredictor-conditioned plausibility, not correctness",
            fontsize=plot_settings.axes["label_size"],
        )
        stem = out_name if len(stacks) == 1 else f"{out_name}_stack{index}"
        save_figure_formats(
            fig,
            out_dir,
            stem,
            savefig_kwargs={"dpi": plot_settings.resolution["dpi"]},
        )
        plt.close(fig)
        n_facets = sum(len(row) for row in stack)
        print(f"saved {stem}.{{pdf,png}} to {out_dir} ({n_facets} alleles, {fig_w:.2f}x{fig_h:.2f} in)")
    (out_dir / f"{out_name}_populations.json").write_text(json.dumps(receipts, indent=2) + "\n")


@app.command()
def main(  # noqa: PLR0913 - explicit CLI and one paired-population rendering pipeline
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
    cohort: Path | None = typer.Option(
        None, "--cohort", help="Frozen cohort JSON; defaults to the benchmark registry."
    ),
    input_spectra: Path | None = typer.Option(
        None, "--input-spectra", help="Independent parquet manifest of model inputs (rawbase, scan)."
    ),
    deleaked: bool = typer.Option(default=False, help="Render on the train/test-deleaked ground truth."),
) -> None:
    """Render class-II search-recovered vs de novo motifs with observed peptide flanks."""
    apply_panel_style()
    gt_parquet, _, suffix = variant("hla2_pxd6939", deleaked=deleaked)
    out_name = f"{name}{suffix}"
    cohort = cohort or Path(BENCHMARKS["hla2_pxd6939"].cohort_path)
    scoped = cohort_labels(gt_parquet, cohort)
    gt, preds, cores = load_inputs(gt_parquet, cohort_rawbases=set(scoped["rawbase"]))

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
    inputs = (
        pd.read_parquet(input_spectra)
        if input_spectra is not None
        else load_input_spectra(
            PRED_DIR,
            gt_parquet,
            cohort,
        )
    )
    populations = {a: mirror_population(gt, preds, core_lookups, a, input_spectra=inputs) for a in facets}
    fig_w = width_in or plot_settings.preset_sizes[width_preset] / 25.4
    _save_motif_atlas(populations, fig_w, out_dir, out_name)


if __name__ == "__main__":
    app()
