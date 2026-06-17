"""End-to-end per-donor proteogenomic mapping CLI."""

from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.proteogenomics.annotate import GtfIndex
from alphanovo.proteogenomics.coordinate_map import Block, CoordinateMap, build_personalized_chromosome
from alphanovo.proteogenomics.decoy import reverse_sequence
from alphanovo.proteogenomics.deliverables import best_category, build_provenance_table, category_summary, sankey
from alphanovo.proteogenomics.fdr import ecdf_fdr
from alphanovo.proteogenomics.orf import six_frame_orfs
from alphanovo.proteogenomics.search import Hit, PeptideSearcher, decoy_class, normalize_il
from alphanovo.proteogenomics.sv_junctions import build_junction_orfs, read_manta_svs
from alphanovo.proteogenomics.transcriptome import build_transcript_orfs, read_exons
from alphanovo.proteogenomics.variants import read_small_variants
from alphanovo.utils.fasta_mapping import parse_fasta

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Per-donor proteogenomic mapping (forces ``run-donor`` to be an explicit subcommand)."""


def load_psms(path: str, min_len: int, max_len: int) -> pd.DataFrame:
    """PSM-level table (one row per spectrum match): I/L-normalized `Sequence`, `Score = exp(score)`."""
    df = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified", "score"])
    df = df.rename(columns={"peptide_prediction_detokenized_unmodified": "Sequence"})
    df = df[df["Sequence"].str.len().between(min_len, max_len)].copy()
    df["Sequence"] = df["Sequence"].map(normalize_il)
    df["Score"] = df["score"].map(lambda s: math.exp(float(s)))
    return df[["Sequence", "Score"]]


def load_peptides(path: str, min_len: int, max_len: int) -> dict[str, float]:
    """Unique peptides for the search, each keyed to its max PSM `Score`."""
    return load_psms(path, min_len, max_len).groupby("Sequence")["Score"].max().to_dict()


def build_fdr_input(
    by_pep: dict[str, list[Hit]],
    psms: pd.DataFrame,
    table: pd.DataFrame,
    gtf: GtfIndex,
) -> pd.DataFrame:
    """Assemble the PSM-level FDR input with genuine target-decoy competition.

    Target peptides (any target hit) reuse their provenance category and are labelled
    ``Decoy="T"``; decoy-only peptides become ``Decoy="D"`` rows carrying the category of
    their best decoy locus, so ``ecdf_fdr`` has the decoy rows its model requires (otherwise
    ``is_d`` is always empty and it raises). Grouped by length only via ``UniqueGenome="All"``
    (the spec removed the track axis), so targets and decoys of a length share one group.

    Parameters
    ----------
    by_pep : dict[str, list[Hit]]
        All hits (target and decoy) per peptide.
    psms : pd.DataFrame
        PSM-level ``Sequence``/``Score`` table.
    table : pd.DataFrame
        Target-peptide provenance (supplies each target peptide's category).
    gtf : GtfIndex
        Annotation, used to categorize decoy-only peptides' loci.

    Returns
    -------
    pd.DataFrame
        PSM-level ``Sequence, Score, Annotation, Decoy, UniqueGenome`` for ``ecdf_fdr``.
    """
    target_cat = dict(zip(table["peptide"], table["category"], strict=True))
    pep_ann: list[tuple[str, str, str]] = []
    for pep, hits in by_pep.items():
        if pep in target_cat:
            pep_ann.append((pep, target_cat[pep], "T"))
        else:
            decoy_hits = [h for h in hits if h.orf.locus.is_decoy]
            pep_ann.append((pep, best_category(decoy_hits, gtf), "D"))
    ann_df = pd.DataFrame(pep_ann, columns=["Sequence", "Annotation", "Decoy"])
    fdr_in = psms.merge(ann_df, on="Sequence", how="inner")
    fdr_in["UniqueGenome"] = "All"
    return fdr_in


def run_donor(  # noqa: PLR0913
    predictions: str,
    ref_fasta: str,
    gtf: str,
    mutect2_vcf: str,
    manta_vcf: str,
    out_dir: str,
    *,
    min_len: int = 9,
    max_len: int = 40,
    window: int = 120,
    q_cutoff: float = 0.01,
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

    Returns
    -------
    Path
        The output directory.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    logger.info("loading reference + annotation")
    # Ensembl FASTA is soft-masked (lowercase) -> uppercase so repeat regions translate normally.
    ref = {c: s.upper() for c, s in parse_fasta(ref_fasta).items()}
    gtf_idx = GtfIndex.from_file(gtf)
    exons = read_exons(gtf)
    small = read_small_variants(mutect2_vcf)
    svs = read_manta_svs(manta_vcf)
    peptides = load_peptides(predictions, min_len, max_len)
    searcher = PeptideSearcher(set(peptides))

    # Stream per chromosome: build personalized seq, search target + decoy + transcripts, keep only
    # hits. ORFs are never accumulated across chromosomes, so peak memory ~= reference + one chromosome.
    hits: list[Hit] = []
    for chrom, seq in ref.items():
        pseq, cmap = build_personalized_chromosome(chrom, seq, small.get(chrom, []))
        hits += searcher.search(six_frame_orfs(chrom, pseq, cmap, min_len))
        decoy_map = CoordinateMap(chrom, [Block(0, len(pseq), chrom, 0, "match", None)])
        hits += searcher.search(six_frame_orfs(chrom, reverse_sequence(pseq), decoy_map, min_len, is_decoy=True))
        hits += searcher.search(build_transcript_orfs(exons, {chrom: (pseq, cmap)}, min_len))
    # SV junctions span chromosomes; built from reference windows (Manta coordinates are reference).
    hits += searcher.search(build_junction_orfs(svs, ref, window, min_len))

    by_pep: dict[str, list[Hit]] = {}
    for h in hits:
        by_pep.setdefault(h.peptide, []).append(h)

    table = build_provenance_table(by_pep, peptides, gtf_idx, ref, donor=Path(predictions).stem)
    table["Decoy"] = [decoy_class(p, by_pep[p]) for p in table["peptide"]]

    # FDR runs at PSM level with genuine target-decoy competition: decoy-only peptides become
    # Decoy="D" rows (the null), grouped by length only (UniqueGenome="All"). Take each target
    # peptide's best (min) Q.
    psms = load_psms(predictions, min_len, max_len)
    fdr_in = build_fdr_input(by_pep, psms, table, gtf_idx)
    try:
        fdr_out = ecdf_fdr(fdr_in)
        table["Q"] = table["peptide"].map(fdr_out.groupby("Sequence")["Q"].min()).fillna(1.0)
    except ValueError as exc:
        logger.warning("FDR not computed ({}); keeping mapped peptides with Q=NaN", exc)
        table["Q"] = float("nan")

    accepted = table if q_cutoff >= 1.0 else table[table["Q"] <= q_cutoff].copy()
    accepted = accepted.rename(columns={"Decoy": "decoy_class"})
    accepted.to_parquet(out / "provenance.parquet")
    category_summary(accepted).to_csv(out / "category_summary.csv", index=False)
    sankey(accepted, str(out / "sankey.html"))
    logger.info("wrote {} accepted peptides to {}", len(accepted), out)
    return out


@app.command("run-donor")
def run_donor_cmd(  # noqa: PLR0913
    predictions: str = typer.Option(...),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    mutect2_vcf: str = typer.Option(...),
    manta_vcf: str = typer.Option(...),
    out_dir: str = typer.Option(...),
    min_len: int = typer.Option(9),
    max_len: int = typer.Option(40),
    window: int = typer.Option(120),
    q_cutoff: float = typer.Option(0.01),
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
    )


if __name__ == "__main__":
    app()
