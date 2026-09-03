"""Assemble the full class-II predictor table: join MHCnuggets-II onto the NetMHCIIpan/MixMHC2pred/BA base.

uv run python -m experiments.immunopeptidomics.hla_2.assemble_classII
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.atomic_io import write_parquet_atomic

app = typer.Typer(add_completion=False, help=__doc__)
BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench"


@app.command()
def run(
    base: str = typer.Option(f"{BENCH}/nmii_cores_ba.parquet", help="NetMHCIIpan/MixMHC2pred/BA base."),
    out: str = typer.Option(f"{BENCH}/nmii_cores_all.parquet", help="Output combined table."),
) -> None:
    """Left-join MHCnuggets-II ic50 (per allele) onto the base table on ``(allele, peptide)``."""
    df = pd.read_parquet(base)
    parts = sorted(Path(f"{BENCH}/mhcnuggets_ii").glob("mhcnuggets_ii_*.parquet"))
    if parts:
        mn = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
        df = df.merge(mn[["allele", "peptide", "mhcnuggets_ic50"]], on=["allele", "peptide"], how="left")
        logger.info(f"mhcnuggets_ic50: {df['mhcnuggets_ic50'].notna().mean():.1%} coverage")
    else:
        logger.warning("no MHCnuggets-II parts found")
    write_parquet_atomic(df, out)
    logger.info(f"assembled {len(df):,} rows, columns={list(df.columns)} -> {out}")


if __name__ == "__main__":
    app()
