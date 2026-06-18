"""End-to-end per-donor proteogenomic mapping CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.deliverables import (
    bcr_peptide_counts,
    category_summary,
    cohort_funnel_edges,
    sankey_funnel,
    spectrum_funnel_edges,
)
from alphanovo.proteogenomics.fdr import ecdf_fdr
from alphanovo.proteogenomics.parallel import default_workers, map_peptides
from alphanovo.proteogenomics.search import PeptideSearcher, normalize_il
from alphanovo.proteogenomics.sv_junctions import read_manta_svs
from alphanovo.proteogenomics.transcriptome import read_exons
from alphanovo.proteogenomics.variants import read_small_variants
from alphanovo.utils.fasta_mapping import parse_fasta

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Per-donor proteogenomic mapping (forces ``run-donor`` to be an explicit subcommand)."""


def load_psms(path: str, min_len: int, max_len: int) -> pd.DataFrame:
    """PSM-level table (one row per spectrum match): I/L-normalized `Sequence`, `Score = max(score, 0)`.

    The AlphaNovo ``score`` is used directly as the confidence, clamped to ``[0, 1]`` by flooring
    negatives at 0 (negative scores carry no positive evidence), so it sits in the FDR's [0,1] ECDF grid.
    """
    df = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified", "score"])
    df = df.rename(columns={"peptide_prediction_detokenized_unmodified": "Sequence"})
    df = df[df["Sequence"].str.len().between(min_len, max_len)].copy()
    df["Sequence"] = df["Sequence"].map(normalize_il)
    df["Score"] = df["score"].astype(float).clip(lower=0.0)
    return df[["Sequence", "Score"]]


def load_peptides(path: str, min_len: int, max_len: int) -> dict[str, float]:
    """Unique peptides for the search, each keyed to its max PSM `Score`."""
    return load_psms(path, min_len, max_len).groupby("Sequence")["Score"].max().to_dict()


def run_donor(  # noqa: PLR0913
    predictions: str,
    ref_fasta: str,
    gtf: str,
    mutect2_vcf: str,
    manta_vcf: str,
    out_dir: str,
    *,
    min_len: int = 8,
    max_len: int = 40,
    window: int = 120,
    q_cutoff: float = 0.01,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
) -> Path:
    """Run the end-to-end per-donor proteogenomic mapping and write deliverables.

    Parameters
    ----------
    predictions : str
        Path to the de novo predictions CSV.
    ref_fasta : str
        Reference genome FASTA (soft-masked lowercase is uppercased on load).
    gtf : str
        Annotation GTF.
    mutect2_vcf : str
        Mutect2 small-variant VCF (header-only stand-in for ref-only donors).
    manta_vcf : str
        Manta structural-variant VCF (header-only stand-in for ref-only donors).
    out_dir : str
        Output directory for the deliverables.
    min_len, max_len : int
        Peptide length filter bounds.
    window : int
        SV-junction flank window in nucleotides.
    q_cutoff : float
        FDR Q-value cutoff; ``>= 1.0`` accepts all mapped peptides.
    window_size : int
        Genomic window (bp) per parallel work unit (within-chromosome parallelism).
    n_workers : int | None
        Worker processes; ``None``/0 uses ``$SLURM_CPUS_PER_TASK`` or all local CPUs.

    Returns
    -------
    Path
        The output directory.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    workers = n_workers or default_workers()
    logger.info("loading reference + annotation")
    # Ensembl FASTA is soft-masked (lowercase) -> uppercase so repeat regions translate normally.
    ref = {c: s.upper() for c, s in parse_fasta(ref_fasta).items()}
    gtf_idx = GtfIndex.from_file(gtf)
    exons = read_exons(gtf)
    small = read_small_variants(mutect2_vcf)
    svs = read_manta_svs(manta_vcf)
    peptides = load_peptides(predictions, min_len, max_len)
    searcher = PeptideSearcher(set(peptides))

    logger.info("searching {} peptides across the genome with {} workers", len(peptides), workers)
    prov, fdr_annotation, decoy_class_by_pep = map_peptides(
        ref,
        small,
        exons,
        svs,
        gtf_idx,
        searcher,
        peptides,
        donor=Path(predictions).stem,
        min_len=min_len,
        max_len=max_len,
        sv_window=window,
        window_size=window_size,
        n_workers=workers,
    )
    prov["decoy_class"] = prov["peptide"].map(decoy_class_by_pep)

    # FDR at PSM level with target-decoy competition, grouped by length only (UniqueGenome="All");
    # take each target peptide's best (min) Q.
    psms = load_psms(predictions, min_len, max_len)
    ann_df = pd.DataFrame(
        [(pep, cat, dec) for pep, (cat, dec) in fdr_annotation.items()],
        columns=["Sequence", "Annotation", "Decoy"],
    )
    fdr_in = psms.merge(ann_df, on="Sequence", how="inner")
    fdr_in["UniqueGenome"] = "All"
    try:
        fdr_out = ecdf_fdr(fdr_in)
        prov["Q"] = prov["peptide"].map(fdr_out.groupby("Sequence")["Q"].min()).fillna(1.0)
    except ValueError as exc:
        logger.warning("FDR not computed ({}); keeping mapped peptides with Q=NaN", exc)
        prov["Q"] = float("nan")

    # Spectrum-level funnel (acquired -> QC gate -> search gate -> origin), built from the full
    # provenance (mapped + FDR-failed) so the gates are visible. `funnel.csv` is summed across
    # donors by `cohort-sankey` into one figure.
    raw_n = len(pd.read_csv(predictions, usecols=["score"]))
    edges = spectrum_funnel_edges(psms, prov, raw_n, q_cutoff)
    pd.DataFrame(edges, columns=["source", "target", "count"]).to_csv(out / "funnel.csv", index=False)
    sankey_funnel(
        edges, str(out / "sankey.html"), title=f"{Path(predictions).stem}: acquired -> QC -> search -> origin"
    )
    # per-peptide BCR spectrum counts so cohort-sankey can split public (>=2 donors) vs private
    bcr_peptide_counts(psms, prov, q_cutoff).to_csv(out / "bcr_peptides.csv", index=False)

    accepted = prov if q_cutoff >= 1.0 else prov[prov["Q"] <= q_cutoff].copy()
    accepted.to_parquet(out / "provenance.parquet")
    category_summary(accepted).to_csv(out / "category_summary.csv", index=False)
    logger.info("wrote {} accepted peptides to {}", len(accepted), out)
    return out


@app.command("cohort-sankey")
def cohort_sankey_cmd(
    runs: str = typer.Option(..., help="root dir with per-donor subdirs each containing funnel.csv"),
    out_html: str = typer.Option(...),
) -> None:
    """Sum every donor's spectrum funnel into one cohort Sankey (spectra don't overlap across donors)."""
    files = sorted(Path(runs).glob("*/funnel.csv"))
    if not files:
        raise typer.BadParameter(f"no */funnel.csv under {runs}")
    funnels = [pd.read_csv(f) for f in files]
    empty = pd.DataFrame(columns=["peptide", "n_spectra"])
    bcr = [
        pd.read_csv(f.parent / "bcr_peptides.csv") if (f.parent / "bcr_peptides.csv").exists() else empty for f in files
    ]
    edges = cohort_funnel_edges(funnels, bcr)
    sankey_funnel(edges, out_html, title=f"cohort ({len(files)} donors): acquired -> QC -> search -> origin")
    logger.info("wrote cohort Sankey from {} donors to {}", len(files), out_html)


@app.command("run-donor")
def run_donor_cmd(  # noqa: PLR0913
    predictions: str = typer.Option(...),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    mutect2_vcf: str = typer.Option(...),
    manta_vcf: str = typer.Option(...),
    out_dir: str = typer.Option(...),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
    window: int = typer.Option(120),
    q_cutoff: float = typer.Option(0.01),
    window_size: int = typer.Option(20_000_000),
    n_workers: int = typer.Option(0, help="0 = $SLURM_CPUS_PER_TASK or all local CPUs"),
) -> None:
    run_donor(
        predictions,
        ref_fasta,
        gtf,
        mutect2_vcf,
        manta_vcf,
        out_dir,
        min_len=min_len,
        max_len=max_len,
        window=window,
        q_cutoff=q_cutoff,
        window_size=window_size,
        n_workers=n_workers or None,
    )


if __name__ == "__main__":
    app()
