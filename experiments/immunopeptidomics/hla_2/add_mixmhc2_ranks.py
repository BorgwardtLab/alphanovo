"""Add an independent class-II predictor (MixMHC2pred-2.0 %Rank_best) to the materialized cores table.

Robustness check: the de novo model ranking should not depend on NetMHCIIpan. This re-scores the exact
peptides already in ``nmii_cores.parquet`` with MixMHC2pred-2.0 (Gfeller lab, PWM/deconvolution — an
independent method from DTU's NNAlign) and joins ``mix_rank`` alongside ``rank_el``.

    uv run python -m experiments.immunopeptidomics.hla_2.add_mixmhc2_ranks \\
        --in $IMMUNO/pxd6939_bench/nmii_cores.parquet --out $IMMUNO/pxd6939_bench/nmii_cores_mix.parquet
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.atomic_io import write_parquet_atomic

app = typer.Typer(add_completion=False, help=__doc__)

MIX_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/mixmhc2pred_2.0/release"
MIX_BIN = f"{MIX_DIR}/MixMHC2pred_unix"
DEFAULT_IN = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench/nmii_cores.parquet"
DEFAULT_OUT = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench/nmii_cores_mix.parquet"


def _mix_allele(allele: str) -> str:
    """``DRB1*11:01`` -> ``DRB1_11_01`` (MixMHC2pred single-chain allele string)."""
    major, minor = allele.split("*")[1].split(":")
    return f"DRB1_{major}_{minor}"


def score_mix(peptides: list[str], mix_allele: str) -> dict[str, float]:
    """MixMHC2pred %Rank_best per peptide; returns {peptide: rank}. Peptides must be 9-25 aa alpha."""
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]
    if not peptides:
        return {}
    with tempfile.TemporaryDirectory() as td:
        inp, out = f"{td}/in.txt", f"{td}/out.txt"
        Path(inp).write_text("\n".join(peptides) + "\n", encoding="utf-8")
        subprocess.run(  # noqa: S603
            [MIX_BIN, "-i", inp, "-o", out, "-a", mix_allele, "--no_context"],
            capture_output=True,
            text=True,
            cwd=MIX_DIR,
            check=False,
        )
        if not os.path.exists(out):
            return {}
        d = pd.read_csv(out, sep="\t", comment="#")
    ranks = pd.to_numeric(d["%Rank_best"], errors="coerce")
    return dict(zip(d["Peptide"].astype(str), ranks, strict=False))


@app.command()
def run(
    in_path: str = typer.Option(DEFAULT_IN, "--in", help="Materialized nmii_cores parquet."),
    out_path: str = typer.Option(DEFAULT_OUT, "--out", help="Output parquet with mix_rank added."),
) -> None:
    """Add a ``mix_rank`` column (MixMHC2pred %Rank_best) to the cores table, per allele."""
    df = pd.read_parquet(in_path)
    df["mix_rank"] = pd.NA
    for allele in sorted(df["allele"].unique()):
        mask = df["allele"] == allele
        peptides = df.loc[mask, "peptide"].astype(str).unique().tolist()
        rank_map = score_mix(peptides, _mix_allele(allele))
        df.loc[mask, "mix_rank"] = df.loc[mask, "peptide"].astype(str).map(rank_map)
        covered = df.loc[mask, "mix_rank"].notna().mean()
        logger.info(f"{allele}: {len(peptides):,} peptides, mix_rank coverage {covered:.1%}")
    df["mix_rank"] = pd.to_numeric(df["mix_rank"], errors="coerce")
    write_parquet_atomic(df, out_path)
    logger.info(f"wrote {len(df):,} rows -> {out_path}")


if __name__ == "__main__":
    app()
