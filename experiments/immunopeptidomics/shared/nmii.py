"""NetMHCIIpan-4.3 scoring that keeps the binding core and %Rank_EL per peptide.

The existing consumers (``binder_by_allele.py``, ``binder_validation.py``) run NetMHCIIpan
only to threshold %Rank_EL into a binder count and discard the ``Core`` column. The
class-II motif and rank-distribution figures need both the raw %Rank_EL and the aligned
9-mer core, so this module returns them per peptide.
"""

import concurrent.futures
import os
import subprocess
import tempfile
from pathlib import Path

import pandas as pd

NETMHCIIPAN_HOME = os.environ.get(
    "NETMHCIIPAN_HOME", "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netMHCIIpan-4.3"
)
NMII = f"{NETMHCIIPAN_HOME}/netMHCIIpan"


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
        cmd = [NMII, "-f", inp, "-inptype", "1", "-a", allele_nmii]
        if binding == "BA":
            cmd.append("-BA")
        cmd += ["-xls", "-xlsfile", xls]
        subprocess.run(cmd, capture_output=True, text=True, check=False)  # noqa: S603
        if not os.path.exists(xls):
            return pd.DataFrame(columns=["peptide", "core", col])
        # NetMHCIIpan-4.3 xls: a leading #command line precedes the real header, so skiprows=2.
        d = pd.read_csv(xls, sep="\t", skiprows=2)
    if binding == "BA":
        rank_col = next((c for c in d.columns if "Rank_BA" in c), None)
    else:
        rank_col = next((c for c in d.columns if c == "Rank_EL" or c.startswith("Rank")), None)
    return pd.DataFrame(
        {
            "peptide": d["Peptide"].astype(str),
            "core": d["Core"].astype(str),
            col: pd.to_numeric(d[rank_col], errors="coerce"),
        }
    )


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
    """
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
