"""Add NetMHCIIpan-4.3 binding-affinity %Rank_BA per DRB1 allele (a predictor-robustness axis).

Scores the peptides already in ``nmii_cores.parquet`` in NetMHCIIpan's binding-affinity (BA) mode, an
axis distinct from the eluted-ligand (EL) rank used elsewhere. One parquet per allele; ``merge``
concatenates them and left-joins onto the given base table on ``(allele, peptide)``.

    uv run python -m experiments.immunopeptidomics.hla_2.add_netmhciipan_ba build \\
        --allele 'DRB1*11:01' --out-dir $IMMUNO/pxd6939_bench/nmii_ba --jobs 16
    uv run python -m experiments.immunopeptidomics.hla_2.add_netmhciipan_ba merge \\
        --in-dir $IMMUNO/pxd6939_bench/nmii_ba --base $IMMUNO/pxd6939_bench/nmii_cores_mix.parquet \\
        --out $IMMUNO/pxd6939_bench/nmii_cores_ba.parquet
"""

from pathlib import Path

import pandas as pd
import typer
from loguru import logger

from experiments.immunopeptidomics.shared.atomic_io import write_parquet_atomic
from experiments.immunopeptidomics.shared.nmii import score_peptides, to_nmii

app = typer.Typer(add_completion=False, help=__doc__)

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
BASE = f"{IMMUNO}/pxd6939_bench/nmii_cores.parquet"


@app.command()
def build(
    allele: str = typer.Option(..., help="DRB1 allele, e.g. 'DRB1*11:01'."),
    out_dir: Path = typer.Option(..., help="Directory for the per-allele parquet."),
    base: str = typer.Option(BASE, help="Base cores parquet (source of peptides per allele)."),
    jobs: int = typer.Option(16, help="Parallel NetMHCIIpan workers."),
    chunk_size: int = typer.Option(2500, help="Peptides per NetMHCIIpan call."),
) -> None:
    """Score one allele's peptides with NetMHCIIpan -BA; write ``[allele, peptide, rank_ba]``."""
    df = pd.read_parquet(base)
    peptides = df.loc[df["allele"] == allele, "peptide"].astype(str).unique().tolist()
    if not peptides:
        raise ValueError(f"no peptides for {allele} in {base}")
    logger.info(f"{allele}: scoring {len(peptides):,} peptides (BA)")
    scored = score_peptides(peptides, to_nmii(allele), binding="BA", chunk_size=chunk_size, jobs=jobs)
    scored = scored[["peptide", "rank_ba"]].drop_duplicates("peptide")
    scored["allele"] = allele
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"nmii_ba_{to_nmii(allele)}.parquet"
    write_parquet_atomic(scored, out_path)
    logger.info(f"{allele}: wrote {len(scored):,} rows -> {out_path}")


@app.command()
def merge(
    in_dir: Path = typer.Option(..., help="Directory of per-allele BA parquets."),
    base: str = typer.Option(f"{IMMUNO}/pxd6939_bench/nmii_cores_mix.parquet", help="Table to join onto."),
    out: str = typer.Option(f"{IMMUNO}/pxd6939_bench/nmii_cores_ba.parquet", help="Output parquet."),
) -> None:
    """Concatenate per-allele BA parquets and left-join ``rank_ba`` onto the base table."""
    parts = sorted(in_dir.glob("nmii_ba_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no BA parquets in {in_dir}")
    ba = pd.concat([pd.read_parquet(p) for p in parts], ignore_index=True)
    df = pd.read_parquet(base).merge(ba, on=["allele", "peptide"], how="left")
    write_parquet_atomic(df, out)
    logger.info(f"merged {len(parts)} alleles; {df['rank_ba'].notna().mean():.1%} rank_ba coverage -> {out}")


if __name__ == "__main__":
    app()
