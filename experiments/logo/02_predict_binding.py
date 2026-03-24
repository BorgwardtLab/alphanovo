"""Predict MHC-I binding affinities for peptides using NetMHCpan 4.2.

Pipeline
--------
::

    filtered_9mers.tsv
           |
           v
    +--------------------+
    | Load peptides      |  Read the peptide column from the TSV.
    +--------------------+
           |
           v
    +--------------------+
    | Predict per allele |  For each allele in the panel, run
    |                    |  NetMHCpan 4.2 to get EL scores
    |                    |  and %rank values.
    +--------------------+
           |
           v
    +--------------------+
    | Best allele        |  For each peptide, keep only the
    | assignment         |  allele with the lowest %rank.
    +--------------------+
           |
           v
    +--------------------+
    | Rank filter        |  Discard peptides above the EL %rank
    |                    |  threshold (default 2.0).
    +--------------------+
           |
           v
    binding_predictions.tsv
    (columns: peptide, best_allele, score, rank)
"""

import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd
import typer
from loguru import logger

app = typer.Typer()

DEFAULT_NETMHCPAN_HOME = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netmhcpan4.2/netMHCpan-4.2"

DEFAULT_ALLELES: list[str] = [
    "HLA-A01:01",
    "HLA-A02:01",
    "HLA-A03:01",
    "HLA-A24:02",
    "HLA-B07:02",
    "HLA-B08:01",
    "HLA-B27:05",
    "HLA-B44:02",
    "HLA-B58:01",
    "HLA-B15:01",
]


def run_netmhcpan(
    peptides: list[str],
    alleles: list[str],
    rank_threshold: float,
    netmhcpan_home: str,
) -> pd.DataFrame:
    """Run NetMHCpan 4.2 and parse the output.

    Parameters
    ----------
    peptides : list[str]
        Peptide sequences to predict.
    alleles : list[str]
        HLA allele names (e.g. ``HLA-A02:01``).
    rank_threshold : float
        Maximum EL %rank to classify as a binder.
    netmhcpan_home : str
        Path to the NetMHCpan installation directory.

    Returns
    -------
    pd.DataFrame
        Binding predictions with columns: ``peptide``, ``best_allele``,
        ``score``, ``rank``.
    """
    binary = Path(netmhcpan_home) / "Linux_x86_64" / "bin" / "netMHCpan-4.2"
    if not binary.exists():
        raise FileNotFoundError(f"NetMHCpan binary not found at {binary}")

    env = {
        **os.environ,
        "NETMHCpan": str(Path(netmhcpan_home) / "Linux_x86_64"),
        "TMPDIR": tempfile.gettempdir(),
    }

    with tempfile.NamedTemporaryFile(mode="w", suffix=".pep", delete=False) as f:
        f.writelines(f"{pep}\n" for pep in peptides)
        pep_file = f.name

    allele_str = ",".join(alleles)
    logger.info(f"Running NetMHCpan 4.2 for {len(peptides)} peptides against {len(alleles)} alleles")

    try:
        result = subprocess.run(  # noqa: S603
            [str(binary), "-p", pep_file, "-a", allele_str, "-l", "9"],
            capture_output=True,
            text=True,
            check=True,
            env=env,
        )
    finally:
        Path(pep_file).unlink(missing_ok=True)

    rows = []
    for raw_line in result.stdout.splitlines():
        stripped = raw_line.strip()
        if not stripped or stripped.startswith(("#", "-", "Pos")):
            continue
        parts = stripped.split()
        if len(parts) < 13:
            continue
        try:
            allele = parts[1].replace("*", "")
            peptide = parts[2]
            score = float(parts[11])
            rank = float(parts[12])
            rows.append({"peptide": peptide, "allele": allele, "score": score, "rank": rank})
        except (ValueError, IndexError):
            continue

    if not rows:
        return pd.DataFrame(columns=["peptide", "best_allele", "score", "rank"])

    results = pd.DataFrame(rows)

    idx = results.groupby("peptide")["rank"].idxmin()
    best = results.loc[idx, ["peptide", "allele", "score", "rank"]].copy()
    best = best.rename(columns={"allele": "best_allele"})

    binders = best[best["rank"] <= rank_threshold].copy()
    binders = binders.sort_values(["best_allele", "rank"]).reset_index(drop=True)

    logger.info(f"Binders (EL %%rank <= {rank_threshold}): {len(binders)} / {len(peptides)} peptides")
    for allele in sorted(binders["best_allele"].unique()):
        count = (binders["best_allele"] == allele).sum()
        logger.info(f"  {allele}: {count} binders")

    return binders


def parse_alleles(alleles_str: str) -> list[str]:
    """Parse comma-separated allele string into a list.

    Parameters
    ----------
    alleles_str : str
        Comma-separated allele names in ``HLA-A02:01`` format.

    Returns
    -------
    list[str]
        Allele names.
    """
    return [a.strip() for a in alleles_str.split(",") if a.strip()]


@app.command()
def main(
    input_path: Path = typer.Option(..., "--input", "-i", help="Input TSV from step 1"),
    output_path: Path = typer.Option(..., "--output", "-o", help="Output TSV file path"),
    alleles: str = typer.Option(
        "",
        "--alleles",
        "-a",
        help="Comma-separated HLA alleles (default: Sidney 2008 supertypes)",
    ),
    rank_threshold: float = typer.Option(
        2.0,
        "--rank-threshold",
        "-t",
        help="EL %%rank threshold (default 2.0)",
    ),
    netmhcpan_home: str = typer.Option(
        DEFAULT_NETMHCPAN_HOME,
        "--netmhcpan-home",
        help="Path to NetMHCpan installation directory",
    ),
) -> None:
    """Predict MHC-I binding for peptides and filter to binders."""
    if not input_path.exists():
        logger.error(f"Input file not found: {input_path}")
        raise typer.Exit(code=1)

    df = pd.read_csv(input_path, sep="\t")
    if df.empty:
        logger.warning("Input TSV is empty, no peptides to predict")
        raise typer.Exit(code=0)

    peptides = df["peptide"].tolist()
    logger.info(f"Loaded {len(peptides)} peptides from {input_path}")

    allele_list = parse_alleles(alleles) if alleles else DEFAULT_ALLELES
    logger.info(f"Using alleles: {', '.join(allele_list)}")

    results = run_netmhcpan(peptides, allele_list, rank_threshold, netmhcpan_home)

    if results.empty:
        logger.warning("No binders found at the given threshold")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(output_path, sep="\t", index=False)
    logger.info(f"Wrote {len(results)} binding predictions to {output_path}")


if __name__ == "__main__":
    app()
