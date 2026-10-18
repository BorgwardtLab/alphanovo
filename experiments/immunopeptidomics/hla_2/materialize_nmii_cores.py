"""Materialize per-peptide NetMHCIIpan %Rank_EL + binding core for PXD006939, per DRB1 allele.

Data layer for the class-II motif mirror. For each DRB1 allele it scores, against that allele,
the GT peptides and each model's de novo predictions drawn from samples carrying the allele.
Samples are multi-allelic, so peptides cannot be attributed to a single DRB1 from metadata.
Both reference and prediction peptides use the same I/L-normalized sequence for
binding prediction. Rebuild core tables and downstream motifs after this input
convention changes. One parquet per allele; ``merge`` concatenates them.

    # one SLURM array task per allele
    uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores build \\
        --allele 'DRB1*11:01' --out-dir $IMMUNO/pxd6939_bench/nmii_cores --jobs 8

    uv run python -m experiments.immunopeptidomics.hla_2.materialize_nmii_cores merge \\
        --in-dir $IMMUNO/pxd6939_bench/nmii_cores --out $IMMUNO/pxd6939_bench/nmii_cores.parquet
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.atomic_io import write_parquet_atomic
from experiments.immunopeptidomics.shared.campaign import models_with_predictions, pred_dir
from experiments.immunopeptidomics.shared.deleak import BENCHMARKS
from experiments.immunopeptidomics.shared.denovo_spectra import load_top_beam
from experiments.immunopeptidomics.shared.nmii import score_peptides, to_nmii, unsupported_residues

app = typer.Typer(add_completion=False, help=__doc__)

# "GT" is handled separately from the ground-truth parquet; every model's predictions directory and the
# set of models to score come from the benchmark registry, so this widens itself as inference lands.
DATASET = "hla2_pxd6939"
IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
GT_PARQUET = f"{IMMUNO}/pxd6939_bench/pxd6939_gt.parquet"
MIN_LEN, MAX_LEN = 9, 25  # NetMHCIIpan class-II supported length window.


def _carrying_samples(gt: pd.DataFrame, allele: str) -> list[str]:
    """Samples whose DRB1 genotype (``dr`` column, ``;``-joined) includes ``allele``."""
    samp_dr = {s: str(g["dr"].iloc[0]).split(";") for s, g in gt.groupby("sample")}
    return [s for s, drs in samp_dr.items() if allele in drs]


def _gt_peptides(gt: pd.DataFrame, samples: list[str]) -> list[str]:
    sub = gt[gt["sample"].isin(samples)]
    peps = sub["peptide_unmod"].dropna().astype(str).str.replace("I", "L", regex=False).unique()
    return [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN]


def _model_peptides(
    pred_dir: str,
    scan_to_sample: dict[tuple[str, int], str],
    samples: list[str],
    *,
    alphabet_contract: str | None = None,
) -> list[str]:
    """Unique top-beam de novo peptides the model emitted on the carrying samples' spectra."""
    preds = load_top_beam(pred_dir, alphabet_contract=alphabet_contract)
    sample_of = [scan_to_sample.get((rb, int(sc))) for rb, sc in zip(preds["rawbase"], preds["scan"], strict=False)]
    preds = preds.assign(sample=sample_of)
    preds = preds[preds["sample"].isin(samples)]
    peps = preds["pep_pred"].unique()
    return [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN]


def _score_peptide_set(
    peptides: list[str],
    allele_nmii: str,
    *,
    chunk_size: int,
    jobs: int,
) -> pd.DataFrame:
    """Score supported peptides while retaining explicit rows for unsupported residues."""
    inputs = pd.DataFrame({"peptide": peptides})
    inputs["scoring_reason"] = inputs["peptide"].map(unsupported_residues)
    supported = inputs.loc[inputs["scoring_reason"] == "", "peptide"].tolist()
    scored = score_peptides(supported, allele_nmii, chunk_size=chunk_size, jobs=jobs)
    result = inputs.merge(scored, on="peptide", how="left", sort=False, validate="one_to_one")
    result["scoring_status"] = (
        result["scoring_reason"].map(lambda reason: "scored" if not reason else "unsupported_residue").astype("string")
    )
    result["scoring_reason"] = result["scoring_reason"].replace("", pd.NA).astype("string")
    return result[["peptide", "core", "rank_el", "scoring_status", "scoring_reason"]]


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
    for model in models_with_predictions(DATASET):
        peptide_sets[model] = _model_peptides(
            pred_dir(DATASET, model),
            scan_to_sample,
            samples,
            alphabet_contract=BENCHMARKS[DATASET].alphabet_contract(model),
        )

    frames = []
    for set_name, peps in peptide_sets.items():
        if not peps:
            logger.warning(f"{allele}/{set_name}: no peptides, skipping")
            continue
        logger.info(f"{allele}/{set_name}: scoring {len(peps):,} peptides")
        scored = _score_peptide_set(peps, allele_nmii, chunk_size=chunk_size, jobs=jobs)
        unsupported = int(scored["rank_el"].isna().sum())
        if unsupported:
            logger.warning(
                f"{allele}/{set_name}: retaining {unsupported:,} peptide(s) with unsupported "
                "NetMHCIIpan residues as explicitly unscored"
            )
        scored["allele"] = allele
        scored["set"] = set_name
        scored["length"] = scored["peptide"].str.len()
        frames.append(scored)

    out = pd.concat(frames, ignore_index=True)
    out_path = out_dir / f"nmii_cores_{allele_nmii}.parquet"
    write_parquet_atomic(out, out_path)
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
    write_parquet_atomic(df, out)
    logger.info(f"merged {len(parts)} alleles, {len(df):,} rows -> {out}")


if __name__ == "__main__":
    app()
