"""NetMHCIIpan-4.3 scoring that keeps the binding core and %Rank_EL per peptide.

The PXD006939 class-II motif producer needs both the percentile rank and aligned
binding core, so this module preserves both for every supported peptide.
"""

import concurrent.futures
import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

NETMHCIIPAN_HOME = os.environ.get(
    "NETMHCIIPAN_HOME", "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3"
)
NMII = f"{NETMHCIIPAN_HOME}/netMHCIIpan"
NETMHCIIPAN_AMINO_ACIDS = frozenset("ACDEFGHIKLMNPQRSTVWY")


def unsupported_residues(peptide: str) -> str:
    """Return residues outside NetMHCIIpan's canonical amino-acid alphabet.

    Parameters
    ----------
    peptide : str
        Unmodified peptide sequence.

    Returns
    -------
    str
        Sorted unique unsupported residues, or an empty string when the peptide
        is supported.
    """
    return "".join(sorted(set(peptide) - NETMHCIIPAN_AMINO_ACIDS))


def to_nmii(drb1: str) -> str:
    """``DRB1*11:01`` -> ``DRB1_1101`` (NetMHCIIpan single-chain allele string)."""
    return "DRB1_" + drb1.split("*")[1].replace(":", "")


def _score_one_chunk(peptides: list[str], allele_nmii: str, binding: str = "EL") -> pd.DataFrame:
    """Score a chunk; return columns ``peptide, core, rank`` (xls row order = input order).

    ``binding`` is ``"EL"`` -> column ``rank_el`` (eluted-ligand %Rank_EL) or ``"BA"`` -> column
    ``rank_ba`` (binding-affinity %Rank_BA, adds ``-BA``).
    """
    col = "rank_ba" if binding == "BA" else "rank_el"
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        Path(inp).write_text("\n".join(peptides) + "\n", encoding="utf-8")
        cmd = [NMII, "-f", "in.txt", "-inptype", "1", "-a", allele_nmii]
        if binding == "BA":
            cmd.append("-BA")
        cmd += ["-xls", "-xlsfile", "out.xls"]
        result = subprocess.run(  # noqa: S603
            cmd,
            cwd=td,
            env={**os.environ, "TMPDIR": ".", "TMP": ".", "TEMP": "."},
            capture_output=True,
            text=True,
            check=True,
        )
        if not os.path.exists(xls):
            raise FileNotFoundError(
                f"NetMHCIIpan succeeded without producing predictions: {xls}\n"
                f"{result.stdout[-2048:]}\n{result.stderr[-2048:]}"
            )
        # NetMHCIIpan-4.3 xls: a leading #command line precedes the real header, so skiprows=2.
        d = pd.read_csv(xls, sep="\t", skiprows=2)
    rank_col = "Rank_BA" if binding == "BA" else "Rank_EL"
    if d["Peptide"].tolist() != peptides:
        raise ValueError("NetMHCIIpan returned incomplete or reordered peptide predictions")
    ranks = pd.to_numeric(d[rank_col], errors="raise")
    if not np.isfinite(ranks).all():
        raise ValueError("NetMHCIIpan returned non-finite peptide ranks")
    return pd.DataFrame({"peptide": d["Peptide"], "core": d["Core"], col: ranks})


def score_peptides(
    peptides: list[str], allele_nmii: str, *, binding: str = "EL", chunk_size: int = 20_000, jobs: int = 1
) -> pd.DataFrame:
    """Score peptides against one NetMHCIIpan allele, keeping core and the chosen %Rank.

    Parameters
    ----------
    peptides : list[str]
        Peptides to score (deduplicate upstream to avoid redundant work).
    allele_nmii : str
        NetMHCIIpan allele string, e.g. ``DRB1_1101`` (see :func:`to_nmii`).
    binding : str
        ``"EL"`` for eluted-ligand %Rank_EL (column ``rank_el``), ``"BA"`` for binding-affinity
        %Rank_BA (column ``rank_ba``).
    chunk_size : int
        Peptides per NetMHCIIpan invocation.
    jobs : int
        Parallel NetMHCIIpan processes over chunks.

    Returns
    -------
    pd.DataFrame
        Columns ``peptide, core, rank_el`` (or ``rank_ba``), one row per scored peptide.

    Raises
    ------
    ValueError
        If ``binding`` is unknown or any peptide contains a residue unsupported
        by NetMHCIIpan.
    """
    if binding not in {"EL", "BA"}:
        raise ValueError(f"unknown NetMHCIIpan binding endpoint: {binding}")
    unsupported = {peptide: residues for peptide in peptides if (residues := unsupported_residues(peptide))}
    if unsupported:
        details = ", ".join(f"{peptide}:{residues}" for peptide, residues in list(unsupported.items())[:5])
        raise ValueError(f"unsupported NetMHCIIpan residues in {len(unsupported)} peptide(s): {details}")
    col = "rank_ba" if binding == "BA" else "rank_el"
    chunks = [peptides[i : i + chunk_size] for i in range(0, len(peptides), chunk_size)]
    if not chunks:
        return pd.DataFrame(columns=["peptide", "core", col])
    if jobs == 1:
        parts = [_score_one_chunk(c, allele_nmii, binding) for c in chunks]
    else:
        with concurrent.futures.ThreadPoolExecutor(max_workers=jobs) as ex:
            parts = list(ex.map(lambda c: _score_one_chunk(c, allele_nmii, binding), chunks))
    return pd.concat(parts, ignore_index=True)
