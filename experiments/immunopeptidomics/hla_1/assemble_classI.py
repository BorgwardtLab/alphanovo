"""Assemble the full class-I predictor table: join every predictor's scores onto the NetMHCpan/MHCflurry/BA base.

uv run python -m experiments.immunopeptidomics.hla_1.assemble_classI
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer(add_completion=False, help=__doc__)
BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench"


def _concat(dirpath: str, glob: str) -> pd.DataFrame:
    parts = sorted(Path(dirpath).glob(glob))
    return pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True) if parts else pd.DataFrame()


@app.command()
def run(
    base: str = typer.Option(f"{BENCH}/classI_ba.parquet", help="NetMHCpan/MHCflurry/BA base table."),
    out: str = typer.Option(f"{BENCH}/classI_all.parquet", help="Output combined table."),
) -> None:
    """Left-join MixMHCpred, BigMHC, MHCnuggets (per-sample) and peptdeep (per-peptide) onto the base."""
    df = pd.read_parquet(base)
    per_sample = {
        "mixmhcpred_rank": (_concat(f"{BENCH}/mixmhcpred", "mixmhcpred_*.parquet"), "mixmhcpred_rank"),
        "bigmhc_el": (_concat(f"{BENCH}/bigmhc", "bigmhc_*.parquet"), "bigmhc_el"),
        "mhcnuggets_ic50": (_concat(f"{BENCH}/mhcnuggets", "mhcnuggets_*.parquet"), "mhcnuggets_ic50"),
    }
    for col, (tbl, _) in per_sample.items():
        if tbl.empty:
            logger.warning(f"{col}: no parts found, skipping")
            continue
        df = df.merge(tbl[["sample", "peptide", col]], on=["sample", "peptide"], how="left")
        logger.info(f"{col}: {df[col].notna().mean():.1%} coverage")

    peptdeep = Path(f"{BENCH}/peptdeep_prob.parquet")
    if peptdeep.exists():
        df = df.merge(pd.read_parquet(peptdeep), on="peptide", how="left")
        logger.info(f"peptdeep_prob: {df['peptdeep_prob'].notna().mean():.1%} coverage")

    df.to_parquet(out, index=False)
    logger.info(f"assembled {len(df):,} rows, columns={list(df.columns)} -> {out}")


if __name__ == "__main__":
    app()
