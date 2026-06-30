"""Class-I binder validation via NetMHCpan-4.2 (best %Rank_EL over a sample's HLA-A/B/C alleles).

A peptide is a binder if its best rank across the alleles is <= threshold (2.0 weak / 0.5 strong,
NetMHCpan conventions). Used for the in-house A375 HLA-I de-novo comparison (no GT): we score what
fraction of each model's confident predictions look like real A375 ligands, vs a shuffled decoy.
"""

from __future__ import annotations

import os
import subprocess
import tempfile

import numpy as np
import pandas as pd

NM = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/netmhcpan4.2/netMHCpan-4.2/netMHCpan"
A375_ALLELES = ["HLA-A01:01", "HLA-A02:01", "HLA-B44:03", "HLA-B57:01", "HLA-C06:02", "HLA-C16:02"]


def best_rank(peptides: list[str], alleles: list[str] = A375_ALLELES) -> np.ndarray:
    """Best (min) NetMHCpan %Rank_EL across alleles, per peptide. NaN-free; class-I lengths 8-14."""
    peptides = [p for p in peptides if 8 <= len(p) <= 14 and p.isalpha()]
    if not peptides:
        return np.array([])
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        subprocess.run(  # noqa: S603
            [NM, "-p", inp, "-a", ",".join(alleles), "-xls", "-xlsfile", xls],
            capture_output=True,
            text=True,
            check=False,
        )
        if not os.path.exists(xls):
            return np.array([])
        d = pd.read_csv(xls, sep="\t", skiprows=1)  # row 1 = allele names; row 2 = Pos/Peptide/.../Rank...
        rank_cols = [c for c in d.columns if c == "Rank" or c.startswith("Rank.")]
        if not rank_cols:
            return np.array([])
        return d[rank_cols].apply(pd.to_numeric, errors="coerce").min(axis=1).to_numpy()


def binder_fracs(ranks: np.ndarray) -> dict:
    r = ranks[~np.isnan(ranks)]
    n = len(r)
    return {
        "n": n,
        "strong_le0.5": round((r <= 0.5).mean(), 3) if n else float("nan"),
        "binder_le2": round((r <= 2.0).mean(), 3) if n else float("nan"),
    }


def shuffle_decoy(peps: list[str], seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for p in peps:
        a = list(p)
        rng.shuffle(a)
        out.append("".join(a))
    return out


if __name__ == "__main__":
    import sys

    peps = sys.argv[1:] or ["SLPNRTYHVL", "KLDVGNAEVK", "NYAERVGAGA"]
    print(dict(zip(peps, best_rank(peps), strict=False)))
