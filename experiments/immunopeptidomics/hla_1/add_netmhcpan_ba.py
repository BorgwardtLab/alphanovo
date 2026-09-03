"""Add NetMHCpan-4.2 binding-affinity %Rank_BA per sample (a predictor-robustness axis for class I).

Scores the peptides already in ``classI_predictors.parquet`` in NetMHCpan's binding-affinity (BA) mode
(``-BA``), best %Rank_BA over the sample's A/B/C genotype. One parquet per sample; ``merge`` joins
``np_ba_rank`` onto the given base table on ``(sample, peptide)``.

    uv run python -m experiments.immunopeptidomics.hla_1.add_netmhcpan_ba build \\
        --sample '3849-BR' --out-dir $IMMUNO/pxd6939_hla1_bench/np_ba --jobs 16
    uv run python -m experiments.immunopeptidomics.hla_1.add_netmhcpan_ba merge \\
        --in-dir $IMMUNO/pxd6939_hla1_bench/np_ba --base $IMMUNO/pxd6939_hla1_bench/classI_predictors_mf.parquet \\
        --out $IMMUNO/pxd6939_hla1_bench/classI_ba.parquet
"""

import concurrent.futures
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.binder_by_allele import NMI

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"
_RANK_BA_COL = 14  # 0-based column index of %Rank_BA in NetMHCpan-4.2 -BA stdout.


def _score_chunk_ba(peptides: list[str], nm_alleles: list[str]) -> dict[str, float]:
    """Best (min) %Rank_BA per peptide over the alleles, parsed from NetMHCpan -BA stdout."""
    with tempfile.NamedTemporaryFile("w", suffix=".pep", delete=False) as f:
        f.writelines(f"{p}\n" for p in peptides)
        pep_file = f.name
    try:
        r = subprocess.run(  # noqa: S603
            [NMI, "-p", pep_file, "-a", ",".join(nm_alleles), "-BA"],
            capture_output=True,
            text=True,
            check=False,
        )
    finally:
        Path(pep_file).unlink(missing_ok=True)
    best: dict[str, float] = {}
    for line in r.stdout.splitlines():
        parts = line.split()
        if len(parts) <= _RANK_BA_COL or not parts[1].startswith("HLA"):
            continue
        try:
            pep, rank_ba = parts[2], float(parts[_RANK_BA_COL])
        except (ValueError, IndexError):
            continue
        if pep not in best or rank_ba < best[pep]:
            best[pep] = rank_ba
    return best


def _best_rank_ba(peptides: list[str], alleles: list[str], jobs: int, chunk_size: int) -> dict[str, float]:
    nm_alleles = ["HLA-" + a.replace("*", "") for a in alleles]
    chunks = [peptides[i : i + chunk_size] for i in range(0, len(peptides), chunk_size)]
    out: dict[str, float] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
        for part in ex.map(lambda c: _score_chunk_ba(c, nm_alleles), chunks):
            for pep, rank in part.items():
                if pep not in out or rank < out[pep]:
                    out[pep] = rank
    return out


@app.command()
def build(  # noqa: PLR0913
    sample: str = typer.Option(..., help="Sample id, e.g. '3849-BR'."),
    out_dir: Path = typer.Option(..., help="Directory for the per-sample parquet."),
    base: str = typer.Option(f"{BENCH}/classI_predictors.parquet", help="Source of peptides per sample."),
    gt_parquet: str = typer.Option(GT_PARQUET, help="GT parquet (source of A/B/C genotype)."),
    jobs: int = typer.Option(16, help="Parallel NetMHCpan workers."),
    chunk_size: int = typer.Option(5000, help="Peptides per NetMHCpan call."),
) -> None:
    """Score one sample's peptides with NetMHCpan -BA best-rank; write ``[sample, peptide, np_ba_rank]``."""
    gt = pd.read_parquet(gt_parquet)
    alleles = str(gt.loc[gt["sample"] == sample, "hla"].iloc[0]).split(";")
    df = pd.read_parquet(base)
    peptides = df.loc[df["sample"] == sample, "peptide"].astype(str).unique().tolist()
    logger.info(f"{sample}: scoring {len(peptides):,} peptides x {len(alleles)} alleles (BA)")
    best = _best_rank_ba(peptides, alleles, jobs, chunk_size)
    out = pd.DataFrame({"peptide": peptides})
    out["np_ba_rank"] = out["peptide"].map(best).astype(float)
    out["np_ba_rank"] = out["np_ba_rank"].replace({np.inf: np.nan})
    out["sample"] = sample
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"np_ba_{sample}.parquet"
    out.to_parquet(out_path, index=False)
    logger.info(f"{sample}: wrote {len(out):,} rows -> {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Directory of per-sample BA parquets."),
    base: str = typer.Option(f"{BENCH}/classI_predictors_mf.parquet", help="Table to join onto."),
    out: str = typer.Option(f"{BENCH}/classI_ba.parquet", help="Output parquet."),
) -> None:
    """Concatenate per-sample BA parquets and left-join ``np_ba_rank`` onto the base table."""
    parts = sorted(in_dir.glob("np_ba_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no BA parquets in {in_dir}")
    ba = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = pd.read_parquet(base).merge(ba, on=["sample", "peptide"], how="left")
    df.to_parquet(out, index=False)
    logger.info(f"merged {len(parts)} samples; {df['np_ba_rank'].notna().mean():.1%} coverage -> {out}")


if __name__ == "__main__":
    app()
