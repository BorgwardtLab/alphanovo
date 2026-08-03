"""Binding-predictor scores for PXD006939 HLA-I de novo peptides found beyond the search engine.

The "beyond the search" panel counts peptides a model reports on spectra MSFragger never identified. A count
alone proves nothing: unidentified spectra are the hard residue of a run (noisy, chimeric, non-peptidic), so
the peptides read off them need orthogonal support before they can be called ligands. This materializes that
support -- NetMHCpan-4.2 best ``%Rank_EL`` over the sample's own A/B/C genotype -- in the same schema as
``classI_predictors.parquet`` (``peptide``, ``np_rank``, ``sample``, ``set``, ``length``), so the rest of the
class-I predictor chain (``add_mhcflurry_ranks``, ``add_netmhcpan_ba``, ``add_mixmhcpred``, ``add_bigmhc``,
``add_mhcnuggets``) attaches to it unchanged.

Peptides are I/L-merged, matching ``materialize_classI_predictors.py``: de novo cannot separate the isobaric
pair, so both collapse to L before scoring and the two tables stay comparable.

Every model with predictions outside the labelled set is included. Models run on ``mgf_labeled/`` have no
unidentified spectra and simply contribute nothing.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders stage
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders build --sample '3849-BR'
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_novel_binders merge
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.materialize_classI_predictors import best_rank_parallel
from experiments.immunopeptidomics.hla_1.materialize_hla1_gt_allele_binders import sample_alleles
from experiments.immunopeptidomics.hla_1.pxd6939_hla1_paths import (
    BENCH,
    GT_PARQUET,
    MAX_LEN,
    MIN_LEN,
    MODEL_NOVEL_PRED_DIRS,
    NOVEL_ALL,
    NOVEL_NP_DIR,
    NOVEL_PREDICTORS,
    NOVEL_SPECTRA,
)
from experiments.immunopeptidomics.shared import denovo_spectra as ds

# Binder call per predictor, matching make_robustness_multi.py: two of the seven read "higher is better".
PREDICTOR_THRESHOLDS = (
    ("np_rank", 2.0, "le"),
    ("np_ba_rank", 2.0, "le"),
    ("mf_pct", 2.0, "le"),
    ("mixmhcpred_rank", 2.0, "le"),
    ("bigmhc_el", 0.5, "ge"),
    ("mhcnuggets_ic50", 500.0, "le"),
    ("peptdeep_prob", 0.5, "ge"),
)

app = typer.Typer(add_completion=False, help=__doc__)


@app.command()
def stage(out: Path = typer.Option(Path(NOVEL_SPECTRA), help="Per-spectrum novel-prediction table.")) -> None:
    """Collect every model's novel predictions on unidentified spectra into one per-spectrum table.

    Kept separate from :func:`build` because the prediction CSVs are hundreds of megabytes per model: the
    array tasks that call NetMHCpan read this table instead of re-parsing them once per sample.
    """
    lab = ds.load_labels(GT_PARQUET)
    frames = []
    for model, pred_dir in MODEL_NOVEL_PRED_DIRS.items():
        # Not `isdir`: staging creates a model's directory before its inference job fills it, so a queued
        # model would raise below and take the whole NetMHCpan chain down with it.
        if not ds.has_predictions(pred_dir):
            logger.warning(f"{model}: no predictions under {pred_dir}, skipping")
            continue
        novel = ds.novel_on_unidentified(ds.load_top_beam(pred_dir), lab, (MIN_LEN, MAX_LEN))
        if novel.empty:
            logger.info(f"{model}: no predictions outside the labelled set")
            continue
        novel = novel.rename(columns={"pep_pred": "peptide"})
        novel["set"] = model
        frames.append(novel)
        logger.info(
            f"{model}: {len(novel):,} novel predictions, {novel['peptide'].nunique():,} unique peptides "
            f"over {novel['sample'].nunique()} samples"
        )
    if not frames:
        raise ValueError("no model has predictions on unidentified spectra")
    out_df = pd.concat(frames, ignore_index=True)[["rawbase", "scan", "sample", "set", "peptide", "score"]]
    out_df.to_parquet(out, index=False)
    logger.info(f"wrote {len(out_df):,} rows -> {out}")


@app.command()
def build(
    sample: str = typer.Option(..., help="Sample id, e.g. '3849-BR'."),
    out_dir: Path = typer.Option(Path(NOVEL_NP_DIR), help="Directory for the per-sample parquet."),
    novel: Path = typer.Option(Path(NOVEL_SPECTRA), help="Staged novel-prediction table."),
    jobs: int = typer.Option(16, help="Parallel NetMHCpan workers."),
    chunk_size: int = typer.Option(5000, help="Peptides per NetMHCpan call."),
) -> None:
    """Score one sample's novel peptides against its own genotype; write its parquet."""
    alleles = sample_alleles(pd.read_parquet(GT_PARQUET, columns=["sample", "hla"]).drop_duplicates())[sample]
    d = pd.read_parquet(novel, columns=["sample", "set", "peptide"])
    d = d[(d["sample"] == sample) & d["peptide"].str.len().between(MIN_LEN, MAX_LEN)]
    sets = {model: set(g["peptide"]) for model, g in d.groupby("set")}
    if not sets:
        raise ValueError(f"no novel peptides staged for sample {sample}")

    all_peps = sorted({p for peps in sets.values() for p in peps})
    logger.info(f"{sample}: {len(all_peps):,} unique novel peptides x {len(alleles)} alleles ({jobs} workers)")
    best = best_rank_parallel(all_peps, alleles, jobs, chunk_size)

    frames = []
    for model, peps in sets.items():
        sub = pd.DataFrame({"peptide": sorted(peps)})
        sub["np_rank"] = sub["peptide"].map(best)
        sub["sample"] = sample
        sub["set"] = model
        sub["length"] = sub["peptide"].str.len()
        frames.append(sub)

    out_df = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"novel_{sample}.parquet"
    out_df.to_parquet(out_path, index=False)
    logger.info(f"{sample}: wrote {len(out_df):,} rows ({out_df['np_rank'].isna().mean():.1%} unscored) -> {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(Path(NOVEL_NP_DIR), help="Directory of per-sample parquets."),
    out: Path = typer.Option(Path(NOVEL_PREDICTORS), help="Combined predictor table."),
) -> None:
    """Concatenate the per-sample parquets into the table the ``add_*`` predictor chain reads."""
    parts = sorted(in_dir.glob("novel_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no per-sample parquets in {in_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(out, index=False)
    binders = df.groupby("set")["np_rank"].apply(lambda r: (r <= 2.0).mean())
    logger.info(f"merged {len(parts)} samples, {len(df):,} rows -> {out}")
    for model, rate in binders.items():
        logger.info(f"  {model}: {rate:.1%} of novel peptides are predicted binders (%Rank_EL <= 2)")


def _concat(dirpath: str, pattern: str) -> pd.DataFrame:
    """Concatenate a predictor's per-sample parts; empty frame when the directory has none yet."""
    parts = sorted(Path(dirpath).glob(pattern))
    if not parts:
        logger.warning(f"no parts in {dirpath}/{pattern}")
        return pd.DataFrame()
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)


@app.command()
def assemble(  # noqa: PLR0913
    base: Path = typer.Option(Path(NOVEL_PREDICTORS), help="NetMHCpan-EL table from `merge`."),
    np_ba_dir: Path = typer.Option(Path(f"{BENCH}/novel_np_ba"), help="NetMHCpan-BA parts."),
    mixmhcpred_dir: Path = typer.Option(Path(f"{BENCH}/novel_mixmhcpred"), help="MixMHCpred parts."),
    bigmhc_dir: Path = typer.Option(Path(f"{BENCH}/novel_bigmhc"), help="BigMHC parts."),
    mhcnuggets_dir: Path = typer.Option(Path(f"{BENCH}/novel_mhcnuggets"), help="MHCnuggets parts."),
    mhcflurry: Path = typer.Option(Path(f"{BENCH}/novel_mf.parquet"), help="MHCflurry whole-table output."),
    peptdeep: Path = typer.Option(Path(f"{BENCH}/novel_peptdeep_prob.parquet"), help="peptdeep table."),
    out: Path = typer.Option(Path(NOVEL_ALL), help="Assembled multi-predictor table."),
) -> None:
    """Join every predictor onto the novel-peptide table.

    ``assemble_classI.py`` cannot be reused: its part directories are hardcoded to the production tables, and
    ``add_mhcnuggets.py`` has no merge command at all. Each right side is deduplicated on its join key first,
    because a duplicated ``(sample, peptide)`` in a part file would otherwise multiply the base rows.
    """
    df = pd.read_parquet(base)
    per_sample = {
        "np_ba_rank": _concat(str(np_ba_dir), "*.parquet"),
        "mixmhcpred_rank": _concat(str(mixmhcpred_dir), "*.parquet"),
        "bigmhc_el": _concat(str(bigmhc_dir), "*.parquet"),
        "mhcnuggets_ic50": _concat(str(mhcnuggets_dir), "*.parquet"),
    }
    if mhcflurry.exists():
        per_sample["mf_pct"] = pd.read_parquet(mhcflurry)
    for col, tbl in per_sample.items():
        if tbl.empty or col not in tbl.columns:
            logger.warning(f"{col}: no usable parts, column will be missing")
            continue
        right = tbl[["sample", "peptide", col]].drop_duplicates(["sample", "peptide"])
        df = df.merge(right, on=["sample", "peptide"], how="left")
    if peptdeep.exists():
        df = df.merge(pd.read_parquet(peptdeep).drop_duplicates("peptide"), on="peptide", how="left")
    else:
        logger.warning(f"{peptdeep} missing, peptdeep_prob will be absent")

    df.to_parquet(out, index=False)
    logger.info(f"assembled {len(df):,} rows, cols={list(df.columns)} -> {out}")
    for col, threshold, direction in PREDICTOR_THRESHOLDS:
        if col not in df:
            continue
        hit = df[col] <= threshold if direction == "le" else df[col] >= threshold
        logger.info(f"  {col}: {hit.mean():.1%} of novel peptides pass ({col} {direction} {threshold:g})")


if __name__ == "__main__":
    app()
