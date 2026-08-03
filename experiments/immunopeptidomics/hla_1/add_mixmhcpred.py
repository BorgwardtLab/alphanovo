"""Add MixMHCpred-2.2 %Rank_bestAllele per sample (independent class-I predictor for robustness).

MixMHCpred (Gfeller lab) is an independent motif/PWM method from NetMHCpan and MHCflurry. Scores the
peptides in ``classI_predictors.parquet`` against each sample's A/B/C genotype and keeps the best
%Rank over the genotype. One parquet per sample; ``merge`` joins ``mixmhcpred_rank`` on ``(sample, peptide)``.

    uv run python -m experiments.immunopeptidomics.hla_1.add_mixmhcpred build --sample '3849-BR' --out-dir ...
    uv run python -m experiments.immunopeptidomics.hla_1.add_mixmhcpred merge --in-dir ...
"""

import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.predictor_envs import MIXMHCPRED, MIXMHCPRED_ALLELES

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BENCH = f"{IMMUNO}/pxd6939_hla1_bench"
GT_PARQUET = f"{BENCH}/pxd6939_hla1_gt.parquet"
MIX_BIN = str(MIXMHCPRED)
SUPPORTED = {line.split("\t")[0] for line in MIXMHCPRED_ALLELES.read_text().splitlines()}


def _mix_allele(allele: str) -> str:
    """``A*01:01`` -> ``A0101`` (MixMHCpred allele string)."""
    return allele.replace("*", "").replace(":", "")


def score_mixmhcpred(peptides: list[str], alleles: list[str]) -> dict[str, float]:
    """MixMHCpred %Rank_bestAllele per peptide over the sample's supported A/B/C alleles."""
    mix_alleles = [a for a in (_mix_allele(x) for x in alleles) if a in SUPPORTED]
    peptides = [p for p in peptides if 8 <= len(p) <= 14 and p.isalpha()]
    if not mix_alleles or not peptides:
        return {}
    with tempfile.TemporaryDirectory() as td:
        inp, out = f"{td}/in.txt", f"{td}/out.txt"
        Path(inp).write_text("\n".join(peptides) + "\n", encoding="utf-8")
        subprocess.run(  # noqa: S603
            [MIX_BIN, "-i", inp, "-o", out, "-a", ",".join(mix_alleles)],
            capture_output=True,
            text=True,
            check=False,
        )
        if not Path(out).exists():
            return {}
        d = pd.read_csv(out, sep="\t", comment="#")
    return dict(zip(d["Peptide"].astype(str), pd.to_numeric(d["%Rank_bestAllele"], errors="coerce"), strict=False))


@app.command()
def build(
    sample: str = typer.Option(..., help="Sample id."),
    out_dir: Path = typer.Option(..., help="Output dir."),
    base: str = typer.Option(f"{BENCH}/classI_predictors.parquet", help="Source of peptides per sample."),
    gt_parquet: str = typer.Option(GT_PARQUET, help="GT parquet (A/B/C genotype)."),
) -> None:
    """Score one sample's peptides with MixMHCpred; write ``[sample, peptide, mixmhcpred_rank]``."""
    gt = pd.read_parquet(gt_parquet)
    alleles = str(gt.loc[gt["sample"] == sample, "hla"].iloc[0]).split(";")
    df = pd.read_parquet(base)
    peptides = df.loc[df["sample"] == sample, "peptide"].astype(str).unique().tolist()
    logger.info(f"{sample}: MixMHCpred on {len(peptides):,} peptides x {len(alleles)} alleles")
    rank_map = score_mixmhcpred(peptides, alleles)
    out = pd.DataFrame({"peptide": peptides})
    out["mixmhcpred_rank"] = out["peptide"].map(rank_map).astype(float)
    out["sample"] = sample
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"mixmhcpred_{sample}.parquet"
    out.to_parquet(out_path, index=False)
    logger.info(
        f"{sample}: wrote {len(out):,} rows ({out['mixmhcpred_rank'].notna().mean():.1%} covered) -> {out_path}"
    )


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Dir of per-sample parquets."),
    base: str = typer.Option(f"{BENCH}/classI_ba.parquet", help="Table to join onto."),
    out: str = typer.Option(f"{BENCH}/classI_mixmhcpred.parquet", help="Output parquet."),
) -> None:
    """Concatenate per-sample parquets and left-join ``mixmhcpred_rank`` onto the base table."""
    parts = sorted(in_dir.glob("mixmhcpred_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no parquets in {in_dir}")
    mp = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = pd.read_parquet(base).merge(mp, on=["sample", "peptide"], how="left")
    df.to_parquet(out, index=False)
    logger.info(f"merged {len(parts)} samples; {df['mixmhcpred_rank'].notna().mean():.1%} coverage -> {out}")


if __name__ == "__main__":
    app()
