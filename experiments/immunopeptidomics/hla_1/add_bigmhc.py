"""Add BigMHC EL presentation score per sample (independent deep-learning class-I predictor).

BigMHC (Karchin lab) is a transformer EL predictor, architecturally independent of NetMHCpan/MHCflurry.
Scores each peptide against the sample's A/B/C genotype and keeps the max BigMHC_EL. One parquet per
sample; ``merge`` joins ``bigmhc_el`` on ``(sample, peptide)``.

    uv run python -m experiments.immunopeptidomics.hla_1.add_bigmhc build --sample '3849-BR' --out-dir ...
    uv run python -m experiments.immunopeptidomics.hla_1.add_bigmhc merge --in-dir ...
"""

import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.predictor_envs import BIGMHC_SRC, predictor_python

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"
# Interpreter and source tree both come from shared/predictor_envs: the env is one of the pixi
# environments in envs/mhc_predictors/pixi.toml, the checkout is licence-free but has no package index.


def _score_one(rows: list[tuple[str, str]], device: str) -> pd.DataFrame:
    """Run BigMHC on a batch of (mhc, pep) rows; return its .prd frame (empty on failure)."""
    with tempfile.TemporaryDirectory() as td:
        inp = f"{td}/in.csv"
        pd.DataFrame(rows, columns=["mhc", "pep"]).to_csv(inp, index=False)
        subprocess.run(  # noqa: S603
            [*predictor_python("bigmhc"), "predict.py", f"-i={inp}", "-m=el", "-a=0", "-p=1", "-c=1", f"-d={device}"],
            cwd=str(BIGMHC_SRC),
            capture_output=True,
            text=True,
            check=False,
        )
        prd = Path(f"{inp}.prd")
        return pd.read_csv(prd) if prd.exists() else pd.DataFrame(columns=["pep", "BigMHC_EL"])


def score_bigmhc(peptides: list[str], alleles: list[str], device: str, chunk_size: int = 20_000) -> dict[str, float]:
    """Max BigMHC_EL per peptide over the sample's A/B/C alleles.

    Scores one allele at a time in peptide chunks so the transformer never holds the full
    peptide x allele matrix in memory (the naive all-at-once build OOMs on large samples).
    """
    peptides = [p for p in peptides if 8 <= len(p) <= 14 and p.isalpha()]
    if not peptides:
        return {}
    best: dict[str, float] = {}
    for allele in alleles:
        for start in range(0, len(peptides), chunk_size):
            chunk = peptides[start : start + chunk_size]
            d = _score_one([(allele, p) for p in chunk], device)
            if d.empty:
                continue
            d["BigMHC_EL"] = pd.to_numeric(d["BigMHC_EL"], errors="coerce")
            for pep, el in zip(d["pep"].astype(str), d["BigMHC_EL"], strict=False):
                if pd.notna(el) and (pep not in best or el > best[pep]):
                    best[pep] = el
    return best


@app.command()
def build(
    sample: str = typer.Option(..., help="Sample id."),
    out_dir: Path = typer.Option(..., help="Output dir."),
    base: str = typer.Option(f"{BENCH}/classI_predictors.parquet", help="Source of peptides per sample."),
    gt_parquet: str = typer.Option(GT_PARQUET, help="GT parquet (A/B/C genotype)."),
    device: str = typer.Option("cpu", help="BigMHC device: 'cpu' or 'cuda'/'0'."),
) -> None:
    """Score one sample's peptides with BigMHC EL; write ``[sample, peptide, bigmhc_el]``."""
    gt = pd.read_parquet(gt_parquet)
    alleles = str(gt.loc[gt["sample"] == sample, "hla"].iloc[0]).split(";")
    df = pd.read_parquet(base)
    peptides = df.loc[df["sample"] == sample, "peptide"].astype(str).unique().tolist()
    logger.info(f"{sample}: BigMHC on {len(peptides):,} peptides x {len(alleles)} alleles (device={device})")
    score = score_bigmhc(peptides, alleles, device)
    out = pd.DataFrame({"peptide": peptides})
    out["bigmhc_el"] = out["peptide"].map(score).astype(float)
    out["sample"] = sample
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"bigmhc_{sample}.parquet"
    out.to_parquet(out_path, index=False)
    logger.info(f"{sample}: wrote {len(out):,} rows ({out['bigmhc_el'].notna().mean():.1%} covered) -> {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Dir of per-sample parquets."),
    base: str = typer.Option(f"{BENCH}/classI_peptdeep.parquet", help="Table to join onto."),
    out: str = typer.Option(f"{BENCH}/classI_all.parquet", help="Output parquet."),
) -> None:
    """Concatenate per-sample parquets and left-join ``bigmhc_el`` onto the base table."""
    parts = sorted(in_dir.glob("bigmhc_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquets in {in_dir}")
    bm = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = pd.read_parquet(base).merge(bm, on=["sample", "peptide"], how="left")
    df.to_parquet(out, index=False)
    logger.info(f"merged {len(parts)} samples; {df['bigmhc_el'].notna().mean():.1%} coverage -> {out}")


if __name__ == "__main__":
    app()
