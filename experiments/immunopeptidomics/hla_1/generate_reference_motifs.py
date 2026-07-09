"""Regenerate class-I reference motifs the way the MHC Motif Viewer does.

Reproduces Rapin et al. (https://pmc.ncbi.nlm.nih.gov/articles/PMC2613509/): score one
million random natural 9-mers with NetMHCpan, keep the top 1% predicted binders, and
build a sequence-weighted, low-count-corrected PSSM. Output is a DTU ``.mat`` file that
drops straight into ``shared.motifs.load_reference_pssm`` and ``plot_motif_logos.py``.

Two steps:

    # 1. build the shared 1M random-9mer pool once
    uv run python -m experiments.immunopeptidomics.hla_1.generate_reference_motifs sample \\
        --fasta $IMMUNO/uniprotkb_proteome_UP000005640_2025_07_16.fasta \\
        --n 1000000 --out $IMMUNO/reference_motifs/pool_9mer.pep

    # 2. build one allele's .mat (one SLURM array task per allele)
    uv run python -m experiments.immunopeptidomics.hla_1.generate_reference_motifs build \\
        --allele HLA-A02:01 --pool $IMMUNO/reference_motifs/pool_9mer.pep \\
        --out-dir $IMMUNO/reference_motifs/generated
"""

import concurrent.futures
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import typer
from loguru import logger

from experiments.immunopeptidomics.hla_1.predict_binding import (
    DEFAULT_NETMHCPAN_HOME,
    _netmhcpan_binary,
    _netmhcpan_env,
    _parse_netmhcpan_stdout,
)
from experiments.immunopeptidomics.shared.pssm import build_logodds_pssm, write_dtu_mat

app = typer.Typer(add_completion=False, help=__doc__)

AA_SET = set("ACDEFGHIKLMNPQRSTVWY")
TOP_FRACTION = 0.01  # Motif Viewer keeps the top 1% best binders.


def _iter_proteome_9mers(fasta: Path, length: int) -> list[str]:
    """All length-``length`` windows over proteome sequences, standard residues only."""
    peptides: list[str] = []
    seq_parts: list[str] = []

    def flush(parts: list[str]) -> None:
        seq = "".join(parts)
        for i in range(len(seq) - length + 1):
            window = seq[i : i + length]
            if AA_SET.issuperset(window):
                peptides.append(window)

    with open(fasta, encoding="utf-8") as handle:
        for line in handle:
            if line.startswith(">"):
                flush(seq_parts)
                seq_parts = []
            else:
                seq_parts.append(line.strip())
    flush(seq_parts)
    return peptides


@app.command()
def sample(
    fasta: Path = typer.Option(..., help="Proteome FASTA to draw natural k-mers from."),
    out: Path = typer.Option(..., help="Output peptide file (one sequence per line)."),
    n: int = typer.Option(1_000_000, help="Number of random k-mers to sample."),
    length: int = typer.Option(9, help="Peptide length."),
    seed: int = typer.Option(0, help="RNG seed for reproducibility."),
) -> None:
    """Sample ``n`` random natural k-mers from the proteome into a peptide file."""
    logger.info(f"Enumerating {length}-mers from {fasta}")
    pool = _iter_proteome_9mers(fasta, length)
    logger.info(f"{len(pool):,} candidate {length}-mers; sampling {n:,}")
    rng = np.random.default_rng(seed)
    replace = n > len(pool)
    idx = rng.choice(len(pool), size=n, replace=replace)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("".join(f"{pool[i]}\n" for i in idx), encoding="utf-8")
    logger.info(f"Wrote {n:,} peptides to {out}")


def _score_chunk(peptides: list[str], allele: str, length: int, netmhcpan_home: str) -> list[float]:
    """Return %Rank_EL for a chunk of peptides against one allele (order preserved)."""
    binary = _netmhcpan_binary(netmhcpan_home)
    env = _netmhcpan_env(netmhcpan_home)
    with tempfile.NamedTemporaryFile("w", suffix=".pep", delete=False) as f:
        f.writelines(f"{p}\n" for p in peptides)
        pep_file = f.name
    try:
        result = subprocess.run(  # noqa: S603
            [str(binary), "-p", pep_file, "-a", allele, "-l", str(length)],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    finally:
        Path(pep_file).unlink(missing_ok=True)
    ranks: dict[str, float] = {}
    for row in _parse_netmhcpan_stdout(result.stdout):
        ranks[str(row["peptide"])] = float(row["rank"])
    return [ranks.get(p, np.inf) for p in peptides]


@app.command()
def build(  # noqa: PLR0913
    allele: str = typer.Option(..., help="NetMHCpan allele, e.g. HLA-A02:01."),
    pool: Path = typer.Option(..., help="Peptide pool file from the sample step."),
    out_dir: Path = typer.Option(..., help="Directory to write the .mat into."),
    length: int = typer.Option(9, help="Peptide length."),
    jobs: int = typer.Option(8, help="Parallel NetMHCpan workers."),
    chunk_size: int = typer.Option(50_000, help="Peptides per NetMHCpan call."),
    netmhcpan_home: str = typer.Option(DEFAULT_NETMHCPAN_HOME, help="NetMHCpan install dir."),
) -> None:
    """Score the pool, keep the top 1% binders, and write the allele's DTU .mat."""
    peptides = pool.read_text(encoding="utf-8").split()
    logger.info(f"{allele}: scoring {len(peptides):,} peptides ({jobs} workers)")
    chunks = [peptides[i : i + chunk_size] for i in range(0, len(peptides), chunk_size)]
    ranks = np.empty(len(peptides))
    with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as pool_exec:
        futures = {
            pool_exec.submit(_score_chunk, chunk, allele, length, netmhcpan_home): ci for ci, chunk in enumerate(chunks)
        }
        for future in concurrent.futures.as_completed(futures):
            ci = futures[future]
            start = ci * chunk_size
            chunk_ranks = future.result()
            ranks[start : start + len(chunk_ranks)] = chunk_ranks

    n_top = max(round(len(peptides) * TOP_FRACTION), 1)
    top_idx = np.argsort(ranks, kind="stable")[:n_top]
    binders = [peptides[i] for i in top_idx]
    worst_rank = ranks[top_idx[-1]]
    logger.info(f"{allele}: top {n_top:,} binders (worst kept %Rank_EL={worst_rank:.3f})")

    pssm = build_logodds_pssm(binders)
    mat_name = "HLA-" + allele.split("-", 1)[1].replace(":", "").replace("*", "")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{mat_name}.mat"
    write_dtu_mat(pssm, mat_name, out_path)
    logger.info(f"{allele}: wrote {out_path}")


if __name__ == "__main__":
    app()
