"""Per-(sample, allele, model) de novo binder counts for PXD006939 HLA-I ("well" breakdown).

Like ``materialize_hla1_binder_counts`` but keyed by SAMPLE: for each sample (well) and each allele in that
sample's A/B/C genotype, count how many of a model's de novo peptides FROM THAT SAMPLE bind that allele
(NetMHCpan %Rank_EL <= 2). This lets a per-sample figure show one well's own alleles.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_binder_counts_persample \
        build --sample '3830-NJF' ...
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_binder_counts_persample merge --in-dir ...
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.binder_by_allele import CLASS_I_RANK, nmi_rank_matrix

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"
PRED = f"{BENCH}/classI_predictors.parquet"
MODELS = ["alphanovo", "instanovoplus", "casanovo", "modanovo", "primenovo"]
MIN_LEN, MAX_LEN = 8, 11


@app.command()
def build(
    sample: str = typer.Option(..., help="Sample id, e.g. '3830-NJF'."),
    out_dir: Path = typer.Option(..., help="Directory for the per-sample parquet."),
) -> None:
    """Score each model's de novo peptides (from this sample) against each of the sample's A/B/C alleles."""
    gt = pd.read_parquet(GT_PARQUET)
    alleles = str(gt.loc[gt["sample"] == sample, "hla"].iloc[0]).split(";")
    preds = pd.read_parquet(PRED)

    rows = []
    for model in MODELS:
        peps = preds.loc[(preds["set"] == model) & (preds["sample"] == sample), "peptide"].astype(str).unique()
        peps = [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN]
        if not peps:
            continue
        rmat = nmi_rank_matrix(peps, alleles)
        for allele in alleles:
            ranks = rmat[allele].dropna()
            n_bind = int((ranks <= CLASS_I_RANK).sum())
            rows.append(
                {
                    "sample": sample,
                    "allele": allele,
                    "model": model,
                    "n_scored": len(ranks),
                    "n_binders": n_bind,
                    "binder_ratio": n_bind / len(ranks) if len(ranks) else float("nan"),
                }
            )
        logger.info(f"{sample}/{model}: scored {len(peps):,} peptides x {len(alleles)} alleles")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"counts_{sample}.parquet"
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    logger.info(f"{sample}: wrote {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Directory of per-sample parquets."),
    out: str = typer.Option(f"{IMMUNO}/../figure_data/hla/binder_counts_by_sample_pxd6939.tsv", help="Combined TSV."),
) -> None:
    """Concatenate per-sample parquets into the combined per-(sample, allele, model) counts TSV."""
    parts = sorted(in_dir.glob("counts_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no per-sample parquets in {in_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_csv(out, sep="\t", index=False)
    logger.info(f"merged {len(parts)} samples, {len(df)} rows -> {out}")


if __name__ == "__main__":
    app()
