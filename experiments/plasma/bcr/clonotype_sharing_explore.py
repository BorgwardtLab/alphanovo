"""Exploratory: public BCR clonotypes shared by >=2 donors vs repertoire depth.

Computed directly from the full-depth pool metadata (model-independent), under every
clonotype-definition variant so we can pick one for the figure:

- clone key:  CDR3 aa  |  V gene + CDR3 aa  |  V gene + J gene + CDR3 aa
- locus:      IGH  |  IGK  |  IGL  |  all

Depth uses the same read-order rarefaction as 12_depth_rarefaction.py: at depth d a
donor contributes its first d productive records (all loci); a clonotype is "present"
for that donor at depth d if its first occurrence is within those d records. A clonotype
is shared if it is present in >=2 donors. Exact CDR3 (no I/L collapse) -- standard for
clonotypes; easy to switch.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from loguru import logger

POOL_DIR = Path(
    os.environ.get(
        "PLASMA_BCR_POOL_DIR",
        "/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/pools_fulldepth",
    )
)
OUT = Path(
    "/fs/gpfs41/lv03/fileset01/pool/pool-mann-borgwardt/alphanovo/figure_data/plasma_bcr/clonotype_sharing_explore"
)
N = 18
DEPTHS = [2000, 5000, 10000, 20000, 34000, 50000, 100000, 200000, 500000, 1000000, 2000000, 3000000, 5000000]
KEYDEFS = ["cdr3", "v+cdr3", "v+j+cdr3"]
SCOPES = ["IGH", "IGK", "IGL", "all"]


def gene(call: pd.Series) -> pd.Series:
    """Gene-level germline from a (possibly multi-)allele call: IGHV3-23*01,... -> IGHV3-23."""
    return call.fillna("").str.split(",").str[0].str.split("*").str[0]


def main() -> None:
    """Sweep clonotype definitions x loci over depth; write the comparison table and plot."""
    OUT.mkdir(parents=True, exist_ok=True)
    acc: dict[tuple[str, str], list[pd.DataFrame]] = {(k, s): [] for k in KEYDEFS for s in SCOPES}
    realized: dict[int, list[int]] = {d: [] for d in DEPTHS}

    for ind in range(1, N + 1):
        m = pd.read_parquet(
            POOL_DIR / f"pool_S{ind:02d}.meta.parquet", columns=["locus", "v_call", "j_call", "cdr3_aa"]
        )
        nrec = len(m)
        for d in DEPTHS:
            realized[d].append(min(d, nrec))
        idx = np.arange(nrec)
        cdr3 = m["cdr3_aa"]
        vg = gene(m["v_call"])
        jg = gene(m["j_call"])
        valid = cdr3.notna() & (cdr3.str.len() > 0)
        keys = {"cdr3": cdr3, "v+cdr3": vg + "|" + cdr3.fillna(""), "v+j+cdr3": vg + "|" + jg + "|" + cdr3.fillna("")}
        for s in SCOPES:
            smask = (valid if s == "all" else valid & (m["locus"] == s)).to_numpy()
            sub_idx = idx[smask]
            for k in KEYDEFS:
                df = pd.DataFrame({"key": keys[k].to_numpy()[smask], "i": sub_idx})
                first = df.groupby("key", sort=False)["i"].min().reset_index()
                first["donor"] = ind
                acc[(k, s)].append(first)
        logger.info(f"Ind{ind:02d}: {nrec:,} records, IGH={(m['locus'] == 'IGH').sum():,}")
        del m

    mean_realized = {d: float(np.mean(realized[d])) for d in DEPTHS}
    rows = []
    for (k, s), parts in acc.items():
        allk = pd.concat(parts, ignore_index=True)
        for d in DEPTHS:
            donors_per_key = allk[allk["i"] < d].groupby("key")["donor"].nunique()
            rows.append(
                {
                    "keydef": k,
                    "scope": s,
                    "depth": d,
                    "mean_realized_records": round(mean_realized[d], 1),
                    "n_clonotypes_total": int(donors_per_key.shape[0]),
                    "n_shared_ge2": int((donors_per_key >= 2).sum()),
                }
            )
    res = pd.DataFrame(rows)
    res.to_csv(OUT / "clonotype_sharing_by_depth.tsv", sep="\t", index=False)

    colors = {"IGH": "#d62728", "IGK": "#1f77b4", "IGL": "#2ca02c", "all": "#555555"}
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), sharex=True)
    for ax, k in zip(axes, KEYDEFS):
        for s in SCOPES:
            sub = res[(res.keydef == k) & (res.scope == s)].sort_values("mean_realized_records")
            ax.plot(sub["mean_realized_records"], sub["n_shared_ge2"], "o-", ms=3.5, color=colors[s], label=s)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_title(f"clone = {k}")
        ax.set_xlabel("productive records/donor (mean, log)")
        ax.grid(True, which="both", alpha=0.3)
        ax.legend(title="locus", fontsize=8)
    axes[0].set_ylabel("clonotypes shared by ≥2 donors")
    fig.suptitle("Public BCR clonotypes shared by ≥2 donors vs repertoire depth (full-depth pools)", y=1.02)
    fig.tight_layout()
    fig.savefig(OUT / "clonotype_sharing_compare.png", dpi=150, bbox_inches="tight")

    pivot = res.pivot_table(index=["keydef", "scope"], columns="depth", values="n_shared_ge2")
    logger.info(f"shared-by->=2 clonotypes by depth:\n{pivot.to_string()}")
    logger.info(f"wrote {OUT / 'clonotype_sharing_by_depth.tsv'} and {OUT / 'clonotype_sharing_compare.png'}")


if __name__ == "__main__":
    main()
