"""End-to-end per-sample proteogenomic mapping CLI."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.fasta_mapping import parse_fasta
from kaleidoscope.annotate import GtfIndex, collapse_priority
from kaleidoscope.deliverables import (
    category_public_personal,
    category_summary,
    cohort_funnel_edges,
    collapse_single_class_forks,
    ig_peptide_counts,
    peptide_candidates,
    sankey_figure,
    spectrum_funnel_edges,
)
from kaleidoscope.fdr import ecdf_fdr
from kaleidoscope.ig import load_peptides, run_ig_control
from kaleidoscope.parallel import default_workers, map_peptides
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import read_exons
from kaleidoscope.variants import read_small_variants

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Kaleidoscope proteogenomic mapping pipeline."""


def load_psms(path: str, min_len: int, max_len: int) -> pd.DataFrame:
    """PSM-level table (one row per spectrum match): `Sequence`, `Pattern`, `Score`.

    `Sequence` is the I/L-normalized resolved de novo prediction; `Pattern` is the
    `sequence_with_bags` anchor-bag string (null/missing -> the resolved `Sequence`, i.e. fully
    resolved). `Score` is the AlphaNovo confidence clamped to [0, 1] (negatives floored at 0).
    Only the length filter is applied here, on the resolved `Sequence`; the de novo score floor
    (`run_pipeline`'s `min_score`) is a separate quality gate applied later, at acceptance, not in this pass.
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


def pattern_seqmap(psms: pd.DataFrame) -> dict[str, str]:
    """Map each search `Pattern` to its de novo `Sequence` (max-score row wins on conflict)."""
    ranked = psms.sort_values("Score", ascending=False).drop_duplicates("Pattern")
    conflicts = psms.groupby("Pattern")["Sequence"].nunique()
    for pat in conflicts.index[conflicts > 1]:
        logger.warning("pattern {} maps to multiple sequences; using the max-score one", pat)
    return dict(zip(ranked["Pattern"], ranked["Sequence"], strict=True))


def _annotate_realizations(realizations: pd.DataFrame) -> pd.DataFrame:
    """Collapse each resolved sequence to one target-winning annotation."""
    rows = []
    for resolved_seq, group in realizations.groupby("resolved_seq"):
        targets = group[~group["is_decoy"]]
        if len(targets):
            rows.append((resolved_seq, collapse_priority(targets["category"]), "T"))
        else:
            rows.append((resolved_seq, collapse_priority(group["category"]), "D"))
    return pd.DataFrame(rows, columns=["resolved_seq", "Annotation", "Decoy"])


def _run_realization_fdr(psms: pd.DataFrame, annotations: pd.DataFrame) -> pd.Series:
    """Return the minimum realization Q-value per resolved sequence."""
    fdr_input = psms.merge(annotations, on="resolved_seq", how="inner")
    try:
        fdr_output = ecdf_fdr(fdr_input, seq_col="resolved_seq", out_col="Q_realization")
    except ValueError as exc:
        logger.warning("Q_realization not computed ({}); keeping Q=1.0", exc)
        return pd.Series(dtype=float)
    return fdr_output.groupby("resolved_seq")["Q_realization"].min()


def run_pipeline(  # noqa: PLR0913
    predictions: str,
    ref_fasta: str,
    gtf: str,
    mutect2_vcf: str,
    out_dir: str,
    *,
    sample: str,
    min_len: int = 8,
    max_len: int = 40,
    q_cutoff: float = 0.01,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
    min_seed: int | None = None,
    min_score: float = 0.0,
    font_size: int = 12,
    fig_width: int | None = None,
    fig_height: int | None = None,
) -> Path:
    """Run end-to-end proteogenomic mapping for one sample and write deliverables.

    Parameters
    ----------
    predictions : str
        Path to the de novo predictions CSV.
    ref_fasta : str
        Reference genome FASTA (soft-masked lowercase is uppercased on load).
    gtf : str
        Annotation GTF.
    mutect2_vcf : str
        Mutect2 small-variant VCF (a header-only file selects reference-only mapping).
    out_dir : str
        Output directory for the deliverables.
    sample : str
        Stable sample label written to provenance and figures.
    min_len, max_len : int
        Peptide length filter bounds.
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
    min_score : float
        De novo confidence floor: ``accepted = (Q_realization <= q_cutoff) and (score >= min_score)``. It
        is a QC gate shown alongside the length gate in the funnel (a ``score pass`` / ``low score`` split
        right after length). The FDR and its decoy null are NOT thresholded by score — every peptide is
        still searched and feeds the full null; the gate only restricts the displayed downstream flow and
        the accepted set. ``0.0`` (default here) disables it; the ``run`` CLI defaults to ``0.9``.
    font_size : int
        Sankey count-label font size.
    fig_width, fig_height : int | None
        Sankey figure size in px. Widen ``fig_width`` to increase horizontal spacing between stages;
        raise ``fig_height`` to spread nodes vertically. ``None`` keeps the figure responsive.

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
    psms = load_psms(predictions, min_len, max_len)
    patterns = psms.groupby("Pattern")["Score"].max().to_dict()
    seqmap = pattern_seqmap(psms)
    searcher = PeptideSearcher(set(patterns), min_seed=min_seed)

    logger.info("searching {} patterns across the genome with {} workers", len(patterns), workers)
    prov, realizations = map_peptides(
        ref,
        small,
        exons,
        gtf_idx,
        searcher,
        patterns,
        seqmap,
        sample=sample,
        min_len=min_len,
        max_len=max_len,
        window_size=window_size,
        n_workers=workers,
    )

    sequence = realizations["pattern"].map(seqmap)

    # Q_realization: PSM x realization rows keyed by resolved_seq; target-wins target/decoy label.
    real_ann = _annotate_realizations(realizations)
    pat2real = realizations[["pattern", "resolved_seq"]].drop_duplicates().rename(columns={"pattern": "Pattern"})
    real_psms = psms.merge(pat2real, on="Pattern", how="inner")
    qreal = _run_realization_fdr(real_psms, real_ann)

    # decoy class per de novo Sequence; agg on the is_decoy column always yields a Series (robust to
    # an empty sample with no hits, where groupby(...).apply would return a DataFrame and break .map).
    if len(realizations):
        decoy_by_seq = realizations.groupby(sequence)["is_decoy"].agg(
            lambda is_decoy: "B" if is_decoy.any() and (~is_decoy).any() else ("D" if is_decoy.all() else "T")
        )
    else:
        decoy_by_seq = pd.Series(dtype="object")
    prov["decoy_class"] = prov["peptide"].map(decoy_by_seq).fillna("T")
    prov["Q_realization"] = prov["resolved_seq"].map(qreal).fillna(1.0)
    # acceptance = passes the (full-null) realization FDR AND clears the de novo score floor. The score
    # gate is orthogonal to the FDR: the decoy null is NOT thresholded by score (every searched peptide,
    # target or decoy, contributes to it); min_score only filters which FDR-passing peptides are kept.
    prov["accepted"] = (prov["Q_realization"] <= q_cutoff) & (prov["score"] >= min_score)

    raw_n = len(pd.read_csv(predictions, usecols=["score"]))
    edges = spectrum_funnel_edges(psms, prov, raw_n, q_cutoff, min_len, max_len, min_score=min_score)
    # funnel.csv keeps the fully-partitioned public/personal forks (conserved, summable across samples);
    # the Sankey collapses single-class forks for a clean figure.
    pd.DataFrame(edges, columns=["source", "target", "count"]).to_csv(out / "funnel.csv", index=False)
    score_stage = "score -> " if min_score > 0 else ""
    sankey_figure(
        collapse_single_class_forks(edges),
        title=f"{sample}: acquired -> length -> {score_stage}map -> FDR -> origin",
        font_size=font_size,
        width=fig_width,
        height=fig_height,
    ).write_html(out / "sankey.html")
    peptide_candidates(psms, prov).to_csv(out / "peptide_candidates.csv", index=False)
    ig_peptide_counts(psms, prov, q_cutoff, min_score=min_score).to_csv(out / "ig_peptides.csv", index=False)
    category_public_personal(psms, prov, q_cutoff).to_csv(out / "category_split.csv", index=False)

    prov.to_parquet(out / "provenance.parquet")  # all fan-out rows; `accepted` flags the gate
    category_summary(prov[prov["accepted"]]).to_csv(out / "category_summary.csv", index=False)
    logger.info("wrote {} provenance rows ({} accepted) to {}", len(prov), int(prov["accepted"].sum()), out)
    return out


@app.command("cohort-sankey")
def cohort_sankey_cmd(
    runs: str = typer.Option(..., help="root dir with per-sample subdirs each containing funnel.csv"),
    out_html: str = typer.Option(...),
    font_size: int = typer.Option(12, help="Sankey count-label font size"),
    fig_width: int = typer.Option(0, help="Sankey width in px (0 = responsive); widen for more stage spacing"),
    fig_height: int = typer.Option(0, help="Sankey height in px (0 = responsive)"),
) -> None:
    """Sum every sample's spectrum funnel into one cohort Sankey."""
    files = sorted(Path(runs).glob("*/funnel.csv"))
    if not files:
        raise typer.BadParameter(f"no */funnel.csv under {runs}")
    funnels = [pd.read_csv(f) for f in files]
    empty = pd.DataFrame(columns=["peptide", "n_spectra"])
    ig_tables = [
        pd.read_csv(f.parent / "ig_peptides.csv") if (f.parent / "ig_peptides.csv").exists() else empty for f in files
    ]
    edges = cohort_funnel_edges(funnels, ig_tables)
    score_stage = "score -> " if any(str(s).startswith("score pass") for s, _, _ in edges) else ""
    sankey_figure(
        collapse_single_class_forks(edges),
        title=f"cohort ({len(files)} samples): acquired -> length -> {score_stage}map -> FDR -> origin",
        font_size=font_size,
        width=fig_width or None,
        height=fig_height or None,
    ).write_html(out_html)
    # Sum each sample's category_split.csv. Spectrum counts are exact because a PSM belongs to one
    # sample; peptide counts are sample-level peptide hits summed across samples, not deduplicated.
    splits = [pd.read_csv(f.parent / "category_split.csv") for f in files if (f.parent / "category_split.csv").exists()]
    if splits:
        num_cols = [c for c in splits[0].columns if c != "category"]
        cohort_split = pd.concat(splits, ignore_index=True).groupby("category", as_index=False)[num_cols].sum()
        cohort_split.to_csv(Path(out_html).parent / "cohort_category_split.csv", index=False)
    logger.info("wrote cohort Sankey from {} samples to {}", len(files), out_html)


@app.command("run")
def run_cmd(  # noqa: PLR0913
    sample: str = typer.Option(..., help="stable sample label written to provenance and figures"),
    predictions: str = typer.Option(...),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    mutect2_vcf: str = typer.Option(...),
    out_dir: str = typer.Option(...),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
    q_cutoff: float = typer.Option(0.01),
    window_size: int = typer.Option(20_000_000),
    n_workers: int = typer.Option(0, help="0 = $SLURM_CPUS_PER_TASK or all local CPUs"),
    min_seed: int = typer.Option(0, help="0 = matcher default (4); set 6 for genome-scale speed"),
    min_score: float = typer.Option(
        0.9, help="accept predictions with Score >= this after full-null FDR calibration (0 disables)"
    ),
    font_size: int = typer.Option(12, help="Sankey count-label font size"),
    fig_width: int = typer.Option(0, help="Sankey width in px (0 = responsive); widen for more stage spacing"),
    fig_height: int = typer.Option(0, help="Sankey height in px (0 = responsive)"),
) -> None:
    run_pipeline(
        predictions,
        ref_fasta,
        gtf,
        mutect2_vcf,
        out_dir,
        sample=sample,
        min_len=min_len,
        max_len=max_len,
        q_cutoff=q_cutoff,
        window_size=window_size,
        n_workers=n_workers or None,
        min_seed=min_seed or None,
        min_score=min_score,
        font_size=font_size,
        fig_width=fig_width or None,
        fig_height=fig_height or None,
    )


@app.command("ig-control")
def ig_control_cmd(  # noqa: PLR0913
    peptides: Path = typer.Option(..., help="text/CSV/TSV peptide list; tables require a 'peptide' column"),
    target_airr: Path = typer.Option(..., help="AIRR TSV for the sample that produced the peptides"),
    control_airr: list[Path] | None = typer.Option(
        None,
        "--control-airr",
        help="AIRR TSV from another sample; repeat to test target specificity",
    ),
    out_dir: Path = typer.Option(..., help="output directory for IG matches and null tables"),
    n_shuffles: int = typer.Option(200, min=2, help="composition-preserving peptide null draws"),
    seed: int = typer.Option(12345, help="random seed for null draws"),
) -> None:
    """Map peptides to a personalized IG repertoire with an independent null."""
    run_ig_control(
        load_peptides(peptides),
        target_airr,
        list(control_airr or []),
        out_dir,
        n_shuffles=n_shuffles,
        seed=seed,
    )


def main() -> None:
    """Run the Kaleidoscope command-line interface."""
    app()


if __name__ == "__main__":
    main()
