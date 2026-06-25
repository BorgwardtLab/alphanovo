"""End-to-end per-donor proteogenomic mapping CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.proteogenomics.annotate import GtfIndex, collapse_priority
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
    """PSM-level table (one row per spectrum match): `Sequence`, `Pattern`, `Score`.

    `Sequence` is the I/L-normalized resolved de novo prediction; `Pattern` is the
    `sequence_with_bags` anchor-bag string (null/missing -> the resolved `Sequence`, i.e. fully
    resolved). `Score` is the AlphaNovo confidence clamped to [0, 1] (negatives floored at 0).
    The length filter is applied on the resolved `Sequence`.
    """
    cols = pd.read_csv(path, nrows=0).columns
    usecols = ["peptide_prediction_detokenized_unmodified", "score"]
    has_bags = "sequence_with_bags" in cols
    if has_bags:
        usecols.append("sequence_with_bags")
    df = pd.read_csv(path, usecols=usecols)
    df = df.rename(columns={"peptide_prediction_detokenized_unmodified": "Sequence"})
    df = df[df["Sequence"].str.len().between(min_len, max_len)].copy()
    df["Sequence"] = df["Sequence"].map(normalize_il)
    if has_bags:
        bags = df["sequence_with_bags"].astype("string")
        df["Pattern"] = bags.where(bags.notna() & (bags.str.len() > 0), df["Sequence"])
    else:
        df["Pattern"] = df["Sequence"]
    df["Score"] = df["score"].astype(float).clip(lower=0.0)
    return df[["Sequence", "Pattern", "Score"]]


def load_peptides(path: str, min_len: int, max_len: int) -> dict[str, float]:
    """Unique search patterns, each keyed to its max PSM `Score`."""
    return load_psms(path, min_len, max_len).groupby("Pattern")["Score"].max().to_dict()


def pattern_seqmap(psms: pd.DataFrame) -> dict[str, str]:
    """Map each search `Pattern` to its de novo `Sequence` (max-score row wins on conflict)."""
    ranked = psms.sort_values("Score", ascending=False).drop_duplicates("Pattern")
    conflicts = psms.groupby("Pattern")["Sequence"].nunique()
    for pat in conflicts.index[conflicts > 1]:
        logger.warning("pattern {} maps to multiple sequences; using the max-score one", pat)
    return dict(zip(ranked["Pattern"], ranked["Sequence"], strict=True))


def _annotate_per_key(realizations: pd.DataFrame, key: str) -> pd.DataFrame:
    """Collapse realizations to one (Annotation, Decoy) per `key`, target-wins.

    Returns a frame with columns [key, "Annotation", "Decoy"]: "T" with the top-priority target
    category if the key has any target realization, else "D" with the top-priority decoy category.
    """
    rows = []
    for k, g in realizations.groupby(key):
        tgt = g[~g["is_decoy"]]
        if len(tgt):
            rows.append((k, collapse_priority(tgt["category"]), "T"))
        else:
            rows.append((k, collapse_priority(g["category"]), "D"))
    return pd.DataFrame(rows, columns=[key, "Annotation", "Decoy"])


def _run_fdr(psms: pd.DataFrame, ann: pd.DataFrame, *, key: str, out_col: str, on: str) -> pd.Series:
    """Run PSM-level `ecdf_fdr` keyed by `key`; return `key -> min Q` (empty Series if no valid group)."""
    fdr_in = psms.merge(ann, on=on, how="inner")
    fdr_in["UniqueGenome"] = "All"
    try:
        fdr_out = ecdf_fdr(fdr_in, seq_col=key, out_col=out_col)
    except ValueError as exc:
        logger.warning("{} not computed ({}); keeping Q=1.0", out_col, exc)
        return pd.Series(dtype=float)
    return fdr_out.groupby(key)[out_col].min()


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
    min_seed: int | None = None,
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
    min_seed : int | None
        Minimum seed-anchor length for genome-order resolution of bagged patterns. ``None``
        keeps the matcher's built-in floor (4); set higher (e.g. 6) at genome scale so short
        seeds do not explode ``verify_pattern`` cost. Shorter-anchor bagged patterns fall to
        the literal-order + isobaric fallback (``order_unverified``); no spectrum is dropped.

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
    psms = load_psms(predictions, min_len, max_len)
    patterns = load_peptides(predictions, min_len, max_len)
    seqmap = pattern_seqmap(psms)
    searcher = PeptideSearcher(set(patterns), min_seed=min_seed)

    logger.info("searching {} patterns across the genome with {} workers", len(patterns), workers)
    prov, realizations = map_peptides(
        ref,
        small,
        exons,
        svs,
        gtf_idx,
        searcher,
        patterns,
        seqmap,
        donor=Path(predictions).stem,
        min_len=min_len,
        max_len=max_len,
        sv_window=window,
        window_size=window_size,
        n_workers=workers,
    )

    # Q_prediction: today's scheme — PSM-level FDR keyed by the de novo Sequence, min Q per Sequence.
    seq_real = realizations.assign(Sequence=realizations["pattern"].map(seqmap))
    pred_ann = _annotate_per_key(seq_real, "Sequence")  # Sequence -> (category, "T"/"D")
    qpred = _run_fdr(psms, pred_ann, key="Sequence", out_col="Q_prediction", on="Sequence")

    # Q_realization: PSM x realization rows keyed by resolved_seq; target-wins target/decoy label.
    real_ann = _annotate_per_key(realizations, "resolved_seq")  # resolved_seq -> (category, "T"/"D")
    pat2real = realizations[["pattern", "resolved_seq"]].drop_duplicates().rename(columns={"pattern": "Pattern"})
    real_psms = psms.merge(pat2real, on="Pattern", how="inner")
    qreal = _run_fdr(real_psms, real_ann, key="resolved_seq", out_col="Q_realization", on="resolved_seq")

    # decoy class per de novo Sequence; agg on the is_decoy column always yields a Series (robust to
    # an empty no-hit donor, where groupby(...).apply would return a DataFrame and break .map).
    if len(seq_real):
        decoy_by_seq = seq_real.groupby("Sequence")["is_decoy"].agg(
            lambda d: "B" if d.any() and (~d).any() else ("D" if d.all() else "T")
        )
    else:
        decoy_by_seq = pd.Series(dtype="object")
    prov["decoy_class"] = prov["peptide"].map(decoy_by_seq).fillna("T")
    prov["Q_prediction"] = prov["peptide"].map(qpred).fillna(1.0)
    prov["Q_realization"] = prov["resolved_seq"].map(qreal).fillna(1.0)
    prov["accepted"] = prov["Q_realization"] <= q_cutoff

    raw_n = len(pd.read_csv(predictions, usecols=["score"]))
    edges = spectrum_funnel_edges(psms, prov, raw_n, q_cutoff, q_col="Q_realization")
    pd.DataFrame(edges, columns=["source", "target", "count"]).to_csv(out / "funnel.csv", index=False)
    sankey_funnel(
        edges,
        str(out / "sankey.html"),
        title=f"{Path(predictions).stem}: acquired -> length -> search -> FDR -> origin",
    )
    bcr_peptide_counts(psms, prov, q_cutoff, q_col="Q_realization").to_csv(out / "bcr_peptides.csv", index=False)

    prov.to_parquet(out / "provenance.parquet")  # all fan-out rows; `accepted` flags the gate
    category_summary(prov[prov["accepted"]]).to_csv(out / "category_summary.csv", index=False)
    logger.info("wrote {} provenance rows ({} accepted) to {}", len(prov), int(prov["accepted"].sum()), out)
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
    sankey_funnel(edges, out_html, title=f"cohort ({len(files)} donors): acquired -> length -> search -> FDR -> origin")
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
    min_seed: int = typer.Option(0, help="0 = matcher default (4); set 6 for genome-scale speed"),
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
        min_seed=min_seed or None,
    )


if __name__ == "__main__":
    app()
