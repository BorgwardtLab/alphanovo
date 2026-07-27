"""End-to-end per-sample proteogenomic mapping CLI."""

import json
import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from alphanovo.utils.fasta_mapping import parse_fasta
from kaleidoscope.annotate import GtfIndex, collapse_priority
from kaleidoscope.deliverables import (
    category_public_personal,
    category_summary,
    collapse_match_modes,
    mapping_summary,
    peptide_candidates,
)
from kaleidoscope.fdr import ecdf_fdr
from kaleidoscope.ig import map_airr_peptides
from kaleidoscope.parallel import default_workers, map_peptides
from kaleidoscope.search import PeptideSearcher, normalize_il
from kaleidoscope.transcriptome import read_exons
from kaleidoscope.variants import read_small_variants

app = typer.Typer(add_completion=False)


@app.callback()
def _main() -> None:
    """Kaleidoscope proteogenomic mapping pipeline."""


def validate_output_path(out: Path, *, generation_marker: str) -> None:
    """Validate that an output path supports safe generation replacement.

    Parameters
    ----------
    out : pathlib.Path
        Output directory to validate.
    generation_marker : str
        File that identifies an existing directory as a replaceable output
        generation.

    Raises
    ------
    ValueError
        If ``out`` is unsafe to replace, including a symlink, non-directory,
        current working directory or its ancestor, or an unmarked existing
        non-empty directory.
    """
    if out.is_symlink() or (out.exists() and not out.is_dir()):
        raise ValueError(f"output path must be a directory or absent, not a file or symlink: {out}")
    resolved_out = out.resolve()
    working_dir = Path.cwd().resolve()
    if resolved_out == working_dir or resolved_out in working_dir.parents:
        raise ValueError(f"output path must not be the working directory or one of its ancestors: {out}")
    marker = out / generation_marker
    if out.exists() and any(out.iterdir()) and (not marker.is_file() or marker.is_symlink()):
        raise ValueError(f"existing non-empty output directory lacks generation marker {generation_marker!r}: {out}")


def publish_generation(staged: Path, out: Path, *, generation_marker: str) -> None:
    """Replace an output directory with one complete staged generation.

    The prior output is restored when publishing the staged directory fails.

    Parameters
    ----------
    staged : pathlib.Path
        Complete sibling directory ready for publication.
    out : pathlib.Path
        Destination directory to replace.
    generation_marker : str
        File that must identify both the staged and any existing output
        generation.

    Raises
    ------
    ValueError
        If the staged or destination directory is unsafe to publish.
    """
    staged_marker = staged / generation_marker
    if staged.is_symlink() or not staged.is_dir() or not staged_marker.is_file() or staged_marker.is_symlink():
        raise ValueError(f"staged output lacks generation marker {generation_marker!r}: {staged}")
    validate_output_path(out, generation_marker=generation_marker)
    backup: Path | None = None
    if out.exists():
        backup = out.parent / f".{out.name}.backup-{uuid.uuid4().hex}"
        out.rename(backup)
    try:
        staged.rename(out)
    except BaseException:
        if backup is not None:
            backup.rename(out)
        raise
    if backup is not None:
        shutil.rmtree(backup)


def file_identity(path: str | Path | None) -> dict[str, str | int] | None:
    """Return a stable local-file identity for a run input.

    Parameters
    ----------
    path : str or pathlib.Path or None
        Input file. ``None`` records that the optional track was not searched.

    Returns
    -------
    dict[str, str or int] or None
        Resolved path, byte length, and nanosecond modification time, or ``None``.
    """
    if path is None:
        return None
    resolved = Path(path).resolve(strict=True)
    stat = resolved.stat()
    return {"path": str(resolved), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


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
    scores = df["score"].astype(float)
    finite = np.isfinite(scores)
    if not finite.all():
        n_invalid = int((~finite).sum())
        raise ValueError(
            f"prediction score column contains {n_invalid} non-finite score value(s); scores must be finite"
        )
    df = df.rename(columns={"peptide_prediction_detokenized_unmodified": "Sequence"})
    df = df[df["Sequence"].str.len().between(min_len, max_len)].copy()
    df["Sequence"] = df["Sequence"].map(normalize_il)
    if has_bags:
        bags = df["sequence_with_bags"].astype("string")
        df["Pattern"] = bags.where(bags.notna() & (bags.str.len() > 0), df["Sequence"])
    else:
        df["Pattern"] = df["Sequence"]
    df["Score"] = scores.loc[df.index].clip(lower=0.0, upper=1.0)
    return df[["Sequence", "Pattern", "Score"]]


def search_inputs(
    psms: pd.DataFrame,
) -> tuple[dict[str, tuple[str, ...]], dict[tuple[str, str], float]]:
    """Build lossless matcher inputs from PSM-level pattern/sequence associations.

    Parameters
    ----------
    psms : pandas.DataFrame
        Table containing ``Pattern``, ``Sequence``, and ``Score``.

    Returns
    -------
    tuple[dict[str, tuple[str, ...]], dict[tuple[str, str], float]]
        Deterministically ordered query sequences per pattern and the maximum score for each
        pattern/query-sequence pair.
    """
    pair_scores = psms.groupby(["Pattern", "Sequence"], sort=True)["Score"].max()
    queries: dict[str, tuple[str, ...]] = {}
    for pattern, scores in pair_scores.groupby(level="Pattern", sort=True):
        queries[pattern] = tuple(scores.index.get_level_values("Sequence"))
    return queries, pair_scores.to_dict()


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


def _search_output_contract(
    summary: pd.DataFrame,
    searcher: PeptideSearcher,
    *,
    sample: str,
    search: dict[str, str | int],
    inputs: dict[str, dict[str, str | int] | None],
) -> tuple[pd.DataFrame, dict]:
    """Append search metrics and build the machine-readable run manifest."""
    search_summary = asdict(searcher.summary)
    settings = summary.loc[0, ["q_cutoff", "min_score"]].to_dict()
    tuning_rows = [
        {"metric": "bag_min_seed", "count": search["bag_min_seed"], **settings},
        *[{"metric": metric, "count": value, **settings} for metric, value in search_summary.items()],
    ]
    manifest = {
        "schema_version": 2,
        "sample": sample,
        "inputs": inputs,
        "search": search,
        "search_summary": search_summary,
    }
    return pd.concat([summary, pd.DataFrame(tuning_rows)], ignore_index=True), manifest


def run_pipeline(  # noqa: PLR0913
    predictions: str,
    ref_fasta: str,
    gtf: str,
    mutect2_vcf: str | None,
    out_dir: str,
    *,
    sample: str,
    ig_airr: str | None = None,
    min_len: int = 8,
    max_len: int = 40,
    q_cutoff: float = 0.01,
    window_size: int = 20_000_000,
    n_workers: int | None = None,
    bag_min_seed: int = 6,
    min_score: float = 0.0,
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
    mutect2_vcf : str | None
        Optional Mutect2 small-variant VCF. ``None`` selects reference-only mapping.
    out_dir : str
        Output directory for the deliverables.
    sample : str
        Stable sample label written to provenance and summary outputs.
    ig_airr : str | None
        Optional sample AIRR TSV. Productive IGH/IGK/IGL records and their reversed decoys join the
        realization FDR; origin priority is ``CDS -> IG -> dark``.
    min_len, max_len : int
        Peptide length filter bounds.
    q_cutoff : float
        FDR Q-value cutoff; ``>= 1.0`` accepts all mapped peptides.
    window_size : int
        Genomic window (bp) per parallel work unit (within-chromosome parallelism).
    n_workers : int | None
        Worker processes; ``None``/0 uses ``$SLURM_CPUS_PER_TASK`` or all local CPUs.
    bag_min_seed : int
        Minimum exact anchor length for additional bag-order verification. The resolved de novo
        sequence and its isobaric variants are always searched. ``3`` enables the broadest supported
        bag-order search; larger values reduce only bag-order expansion.
    min_score : float
        De novo confidence floor applied to accepted mappings after full-null FDR calibration.
        ``0.0`` disables the score gate; the ``run`` CLI defaults to ``0.9``.

    Returns
    -------
    Path
        The output directory.
    """
    out = Path(out_dir)
    validate_output_path(out, generation_marker="run_manifest.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    input_contract = {
        "predictions": file_identity(predictions),
        "ref_fasta": file_identity(ref_fasta),
        "gtf": file_identity(gtf),
        "mutect2_vcf": file_identity(mutect2_vcf),
        "ig_airr": file_identity(ig_airr),
    }
    workers = n_workers or default_workers()
    logger.info("loading reference + annotation")
    # Ensembl FASTA is soft-masked (lowercase) -> uppercase so repeat regions translate normally.
    ref = {c: s.upper() for c, s in parse_fasta(ref_fasta).items()}
    gtf_idx = GtfIndex.from_file(gtf)
    exons = read_exons(gtf)
    small = read_small_variants(mutect2_vcf) if mutect2_vcf is not None else {}
    psms = load_psms(predictions, min_len, max_len)
    queries, query_scores = search_inputs(psms)
    searcher = PeptideSearcher(queries, bag_min_seed=bag_min_seed)

    logger.info("searching {} patterns across the genome with {} workers", len(queries), workers)
    prov, realizations = map_peptides(
        ref,
        small,
        exons,
        gtf_idx,
        searcher,
        query_scores,
        sample=sample,
        min_len=min_len,
        max_len=max_len,
        window_size=window_size,
        n_workers=workers,
    )
    if ig_airr is not None:
        logger.info("searching optional AIRR target-decoy track")
        airr_prov, airr_realizations = map_airr_peptides(ig_airr, searcher, query_scores, sample)
        prov = collapse_match_modes(pd.concat([prov, airr_prov], ignore_index=True))
        realizations = collapse_match_modes(pd.concat([realizations, airr_realizations], ignore_index=True))

    sequence = realizations["query_sequence"]

    # Q_realization: PSM x realization rows keyed by resolved_seq; target-wins target/decoy label.
    real_ann = _annotate_realizations(realizations)
    pat2real = (
        realizations[["pattern", "query_sequence", "resolved_seq"]]
        .drop_duplicates()
        .rename(columns={"pattern": "Pattern", "query_sequence": "Sequence"})
    )
    real_psms = psms.merge(pat2real, on=["Pattern", "Sequence"], how="inner")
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
    summary = mapping_summary(psms, prov, raw_n, q_cutoff, min_score=min_score)
    summary, run_manifest = _search_output_contract(
        summary,
        searcher,
        sample=sample,
        search={
            "resolved_sequence_search": "always",
            "isobaric_substitutions": "single substitution per realized sequence",
            "bag_order_search": "threshold controlled",
            "bag_min_seed": bag_min_seed,
            "min_len": min_len,
            "max_len": max_len,
        },
        inputs=input_contract,
    )
    staged = Path(tempfile.mkdtemp(prefix=f".{out.name}.tmp-", dir=out.parent))
    try:
        prov.to_parquet(staged / "provenance.parquet")
        peptide_candidates(psms, prov).to_csv(staged / "peptide_candidates.csv", index=False)
        summary.to_csv(staged / "mapping_summary.csv", index=False)
        (staged / "run_manifest.json").write_text(json.dumps(run_manifest, indent=2) + "\n")
        category_public_personal(psms, prov, q_cutoff, min_score=min_score).to_csv(
            staged / "category_split.csv", index=False
        )
        category_summary(prov[prov["accepted"]]).to_csv(staged / "category_summary.csv", index=False)
        publish_generation(staged, out, generation_marker="run_manifest.json")
    except BaseException:
        if staged.exists():
            shutil.rmtree(staged)
        raise
    logger.info("wrote {} provenance rows ({} accepted) to {}", len(prov), int(prov["accepted"].sum()), out)
    return out


@app.command("run")
def run_cmd(  # noqa: PLR0913
    sample: str = typer.Option(..., help="stable sample label written to mapping outputs"),
    predictions: str = typer.Option(...),
    ref_fasta: str = typer.Option(...),
    gtf: str = typer.Option(...),
    mutect2_vcf: str | None = typer.Option(None, help="optional uncompressed sample Mutect2 .vcf"),
    ig_airr: str | None = typer.Option(None, help="optional sample AIRR TSV for IG assignment"),
    out_dir: str = typer.Option(...),
    min_len: int = typer.Option(8),
    max_len: int = typer.Option(40),
    q_cutoff: float = typer.Option(0.01),
    window_size: int = typer.Option(20_000_000),
    n_workers: int = typer.Option(0, help="0 = $SLURM_CPUS_PER_TASK or all local CPUs"),
    bag_min_seed: int = typer.Option(
        6,
        min=3,
        help="minimum exact anchor for extra bag-order search; resolved-sequence search is always retained",
    ),
    min_score: float = typer.Option(
        0.9, help="accept predictions with Score >= this after full-null FDR calibration (0 disables)"
    ),
) -> None:
    run_pipeline(
        predictions,
        ref_fasta,
        gtf,
        mutect2_vcf,
        out_dir,
        sample=sample,
        ig_airr=ig_airr,
        min_len=min_len,
        max_len=max_len,
        q_cutoff=q_cutoff,
        window_size=window_size,
        n_workers=n_workers or None,
        bag_min_seed=bag_min_seed,
        min_score=min_score,
    )


def main() -> None:
    """Run the Kaleidoscope command-line interface."""
    app()


if __name__ == "__main__":
    main()
