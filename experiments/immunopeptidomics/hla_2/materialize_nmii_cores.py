"""Materialize per-peptide NetMHCIIpan %Rank_EL + binding core for PXD006939, per DRB1 allele.

Shared data layer for the class-II per-allele figures (rank-distribution ridgeline, core-motif
mirror). For each DRB1 allele it scores, against that allele, the GT peptides and each model's de
novo predictions drawn from the samples that carry the allele (the carrying-sample convention used
in ``binder_by_allele.py`` — samples are multi-allelic so peptides can't be attributed to a single
DRB1 from metadata). One parquet per allele; ``merge`` concatenates them.

    # one SLURM array task per allele
    uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores build \\
        --allele 'DRB1*11:01' --out-dir $IMMUNO/pxd6939_bench/nmii_cores --jobs 8

    uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores merge \\
        --in-dir $IMMUNO/pxd6939_bench/nmii_cores --out $IMMUNO/pxd6939_bench/nmii_cores.parquet
"""

import os
import sys
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "shared"))
import eval as ev

from experiments.immunopeptidomics.shared.nmii import score_peptides, to_nmii

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
GT_PARQUET = f"{IMMUNO}/pxd6939_bench/pxd6939_gt.parquet"
MIN_LEN, MAX_LEN = 9, 25  # NetMHCIIpan class-II supported length window.

# set label -> predictions dir. "GT" is handled separately from the ground-truth parquet.
MODEL_PRED_DIRS = {
    "alphanovo": f"{IMMUNO}/pxd6939_bench/predictions",
    "casanovo": f"{IMMUNO}/external_bench/pxd6939/predictions/casanovo",
    "instanovo": f"{IMMUNO}/external_bench/pxd6939/predictions/instanovo",
    "instanovoplus": f"{IMMUNO}/external_bench/pxd6939/predictions/instanovoplus",
    "modanovo": f"{IMMUNO}/external_bench/pxd6939/predictions/modanovo",
    "primenovo": f"{IMMUNO}/external_bench/pxd6939/predictions/primenovo",
    "rnova": f"{IMMUNO}/external_bench/pxd6939/predictions/rnova",
}


def _carrying_samples(gt: pd.DataFrame, allele: str) -> list[str]:
    """Samples whose DRB1 genotype (``dr`` column, ``;``-joined) includes ``allele``."""
    samp_dr = {s: str(g["dr"].iloc[0]).split(";") for s, g in gt.groupby("sample")}
    return [s for s, drs in samp_dr.items() if allele in drs]


def _gt_peptides(gt: pd.DataFrame, samples: list[str]) -> list[str]:
    sub = gt[gt["sample"].isin(samples)]
    peps = sub["peptide_unmod"].dropna().astype(str).unique()
    return [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN]


def _model_peptides(pred_dir: str, scan_to_sample: dict[tuple[str, int], str], samples: list[str]) -> list[str]:
    """Unique top-beam de novo peptides the model emitted on the carrying samples' spectra."""
    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds = preds.drop_duplicates(["rawbase", "scan"])
    sample_of = [scan_to_sample.get((rb, int(sc))) for rb, sc in zip(preds["rawbase"], preds["scan"], strict=False)]
    preds = preds.assign(sample=sample_of)
    preds = preds[preds["sample"].isin(samples)]
    peps = preds[pep_col].dropna().astype(str).map(ev.il).unique()
    return [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN]


@app.command()
def build(
    allele: str = typer.Option(..., help="DRB1 allele, e.g. 'DRB1*11:01'."),
    out_dir: Path = typer.Option(..., help="Directory to write the per-allele parquet."),
    gt_parquet: str = typer.Option(GT_PARQUET, help="PXD006939 HLA-II GT parquet."),
    jobs: int = typer.Option(8, help="Parallel NetMHCIIpan workers."),
    chunk_size: int = typer.Option(2500, help="Peptides per NetMHCIIpan call (small => more parallelism)."),
) -> None:
    """Score GT + every model's de novo peptides for one allele; persist rank + core."""
    gt = pd.read_parquet(gt_parquet)
    samples = _carrying_samples(gt, allele)
    if not samples:
        raise ValueError(f"no samples carry {allele}")
    logger.info(f"{allele}: carried by {len(samples)} samples {samples}")
    scan_to_sample = {
        (r.rawbase, int(r.scan)): r.sample
        for r in gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "sample"]].itertuples()
    }
    allele_nmii = to_nmii(allele)

    peptide_sets: dict[str, list[str]] = {"GT": _gt_peptides(gt, samples)}
    for model, pred_dir in MODEL_PRED_DIRS.items():
        peptide_sets[model] = _model_peptides(pred_dir, scan_to_sample, samples)

    frames = []
    for set_name, peps in peptide_sets.items():
        if not peps:
            logger.warning(f"{allele}/{set_name}: no peptides, skipping")
            continue
        logger.info(f"{allele}/{set_name}: scoring {len(peps):,} peptides")
        scored = score_peptides(peps, allele_nmii, chunk_size=chunk_size, jobs=jobs)
        scored["allele"] = allele
        scored["set"] = set_name
        scored["length"] = scored["peptide"].str.len()
        frames.append(scored)

    out = pd.concat(frames, ignore_index=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"nmii_cores_{allele_nmii}.parquet"
    out.to_parquet(out_path, index=False)
    logger.info(f"{allele}: wrote {len(out):,} rows -> {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Directory of per-allele parquets."),
    out: Path = typer.Option(..., help="Combined output parquet."),
) -> None:
    """Concatenate the per-allele parquets into one table."""
    parts = sorted(in_dir.glob("nmii_cores_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no per-allele parquets in {in_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_parquet(out, index=False)
    logger.info(f"merged {len(parts)} alleles, {len(df):,} rows -> {out}")


if __name__ == "__main__":
    app()
