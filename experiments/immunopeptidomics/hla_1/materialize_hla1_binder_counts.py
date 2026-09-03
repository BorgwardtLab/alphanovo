"""Per-(allele, model) de novo binder counts for PXD006939 HLA-I (for the logo + binder-count figure).

For each of the 35 class-I alleles and each de novo model, counts how many of the model's de novo peptides
(drawn from the samples carrying that allele) NetMHCpan-4.2 predicts bind THAT allele (%Rank_EL <= 2), and
the fraction of the model's scored peptides that are binders. This is the per-allele analogue of the
per-sample ``binder_<model>.csv`` (which is best-over-genotype), matching the A375 logo_binder_counts figure.

    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_binder_counts build --allele 'A*02:01' ...
    uv run python -m experiments.immunopeptidomics.hla_1.materialize_hla1_binder_counts merge --in-dir ...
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
    allele: str = typer.Option(..., help="Allele, e.g. 'A*02:01'."),
    out_dir: Path = typer.Option(..., help="Directory for the per-allele parquet."),
) -> None:
    """Score each model's de novo peptides against ``allele`` with NetMHCpan; count binders."""
    gt = pd.read_parquet(GT_PARQUET)
    samp_alleles = {s: str(g["hla"].iloc[0]).split(";") for s, g in gt.groupby("sample")}
    carrying = [s for s, al in samp_alleles.items() if allele in al]
    preds = pd.read_parquet(PRED)

    rows = []
    for model in MODELS:
        peps = preds.loc[(preds["set"] == model) & preds["sample"].isin(carrying), "peptide"].astype(str).unique()
        peps = [p for p in peps if MIN_LEN <= len(p) <= MAX_LEN]
        if not peps:
            rows.append({"allele": allele, "model": model, "n_scored": 0, "n_binders": 0, "binder_ratio": float("nan")})
            continue
        ranks = nmi_rank_matrix(peps, [allele])[allele]
        scored = ranks.dropna()
        n_bind = int((scored <= CLASS_I_RANK).sum())
        rows.append(
            {
                "allele": allele,
                "model": model,
                "n_scored": len(scored),
                "n_binders": n_bind,
                "binder_ratio": n_bind / len(scored) if len(scored) else float("nan"),
            }
        )
        logger.info(f"{allele}/{model}: {n_bind:,}/{len(scored):,} binders")

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"counts_{allele.replace('*', '').replace(':', '')}.parquet"
    pd.DataFrame(rows).to_parquet(out_path, index=False)
    logger.info(f"{allele}: wrote {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Directory of per-allele parquets."),
    out: str = typer.Option(f"{IMMUNO}/../figure_data/hla/reference_binder_counts_pxd6939.tsv", help="Combined TSV."),
) -> None:
    """Concatenate the per-allele parquets into the combined counts TSV used by the figure."""
    parts = sorted(in_dir.glob("counts_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no per-allele parquets in {in_dir}")
    df = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df.to_csv(out, sep="\t", index=False)
    logger.info(f"merged {len(parts)} alleles, {len(df)} rows -> {out}")


if __name__ == "__main__":
    app()
