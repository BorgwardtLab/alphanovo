"""Per-allele GT binder rate for PXD006939 (dataset QC, not model eval).

Samples are multi-allelic, so a GT peptide cannot be attributed to one allele from metadata. Instead we
report, per allele A, the fraction of GT peptides observed in samples carrying A that NetMHC predicts as
binders to A (%Rank_EL below threshold) -- i.e. how much of each allele's samples' ligandome is explained
by A. Class I uses NetMHCpan-4.2 (all alleles in one -xls call, batched); class II uses NetMHCIIpan-4.3
(one allele per call). Counts reported: samples carrying A, unique GT peptides in those samples (NetMHC
length-supported), and their GT PSMs.

Usage: binder_by_allele.py {I|II} <gt.parquet> <out.tsv>
"""

import os
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

from experiments.immunopeptidomics.shared.predictor_envs import NETMHCIIPAN, NETMHCPAN

NMI = str(NETMHCPAN)
NMII = str(NETMHCIIPAN)
CLASS_I_RANK, CLASS_II_RANK = 2.0, 5.0  # NetMHCpan weak-binder (I) and NetMHCIIpan (II) %Rank_EL cutoffs


def nmi_rank_matrix(peptides: list[str], alleles: list[str]) -> pd.DataFrame:
    """NetMHCpan-4.2 %Rank_EL per (peptide, allele); index = peptide, columns = allele. Batched."""
    out = pd.DataFrame(index=peptides, columns=alleles, dtype=float)
    nm_alleles = ["HLA-" + a.replace("*", "") for a in alleles]
    for start in range(0, len(peptides), 20000):
        chunk = peptides[start : start + 20000]
        with tempfile.TemporaryDirectory() as td:
            inp, xls = f"{td}/in.txt", f"{td}/out.xls"
            with open(inp, "w") as f:
                f.write("\n".join(chunk) + "\n")
            # Native tools have fixed-width path buffers; keep their paths relative
            # while the private working directory remains inside the configured TMPDIR.
            result = subprocess.run(  # noqa: S603
                [NMI, "-p", "in.txt", "-a", ",".join(nm_alleles), "-xls", "-xlsfile", "out.xls"],
                cwd=td,
                env={**os.environ, "TMPDIR": ".", "TMP": ".", "TEMP": "."},
                capture_output=True,
                text=True,
                check=True,
            )
            if not os.path.exists(xls):
                raise FileNotFoundError(
                    f"NetMHCpan succeeded without producing predictions: {xls}\n"
                    f"{result.stdout[-2048:]}\n{result.stderr[-2048:]}"
                )
            d = pd.read_csv(xls, sep="\t", skiprows=1)
            rank_cols = [c for c in d.columns if c == "Rank" or c.startswith("Rank.")]
            peps = d["Peptide"].tolist()
            if peps != chunk or len(rank_cols) != len(alleles):
                raise ValueError("NetMHCpan returned incomplete or reordered peptide/allele predictions")
            for allele, rank_column in zip(alleles, rank_cols, strict=True):
                ranks = pd.to_numeric(d[rank_column], errors="raise").to_numpy()
                if not np.isfinite(ranks).all():
                    raise ValueError("NetMHCpan returned non-finite peptide ranks")
                out.loc[peps, allele] = ranks
    return out


def nmii_ranks(peptides: list[str], allele_nmii: str) -> np.ndarray:
    """NetMHCIIpan-4.3 %Rank_EL for peptides against one allele (NetMHCIIpan allele string)."""
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        result = subprocess.run(  # noqa: S603
            [NMII, "-f", "in.txt", "-inptype", "1", "-a", allele_nmii, "-xls", "-xlsfile", "out.xls"],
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
        # NetMHCIIpan-4.3 xls has an extra leading #command line (class-I NetMHCpan-4.2 does not), so the
        # real header (Pos/Peptide/.../Rank_EL) is the 3rd row -> skiprows=2.
        d = pd.read_csv(xls, sep="\t", skiprows=2)
        if d["Peptide"].tolist() != peptides:
            raise ValueError("NetMHCIIpan returned incomplete or reordered peptide predictions")
        ranks = pd.to_numeric(d["Rank_EL"], errors="raise").to_numpy()
        if not np.isfinite(ranks).all():
            raise ValueError("NetMHCIIpan returned non-finite peptide ranks")
        return ranks


def to_nmii(drb1: str) -> str:
    """DRB1*11:01 -> DRB1_1101 (NetMHCIIpan single-chain allele string)."""
    return "DRB1_" + drb1.split("*")[1].replace(":", "")


def main() -> None:
    cls, gt_path, out = sys.argv[1], sys.argv[2], sys.argv[3]
    geno_col = "hla" if cls == "I" else "dr"
    gt = pd.read_parquet(gt_path)
    lo, hi = (8, 11) if cls == "I" else (9, 25)
    gt = gt[gt["nAA"].between(lo, hi)]

    # sample -> alleles; allele -> samples
    samp_alleles = {s: str(g[geno_col].iloc[0]).split(";") for s, g in gt.groupby("sample")}
    if cls == "I":
        loci = ("A", "B", "C")
        alleles = sorted({a for al in samp_alleles.values() for a in al if a[:1] in loci})
    else:
        alleles = sorted({a for al in samp_alleles.values() for a in al if a.startswith("DRB1")})
    allele_samples = {a: [s for s, al in samp_alleles.items() if a in al] for a in alleles}

    per_sample_peps = {s: g["peptide_unmod"].dropna().astype(str).unique().tolist() for s, g in gt.groupby("sample")}
    psm_by_sample = gt.groupby("sample").size().to_dict()

    rows = []
    if cls == "I":
        all_peps = sorted({p for ps in per_sample_peps.values() for p in ps})
        print(f"class I: {len(all_peps)} unique peptides x {len(alleles)} alleles", flush=True)
        rmat = nmi_rank_matrix(all_peps, alleles)
        for a in alleles:
            samples = allele_samples[a]
            peps = sorted({p for s in samples for p in per_sample_peps[s]})
            r = rmat.loc[peps, a].to_numpy(dtype=float)
            r = r[~np.isnan(r)]
            pct = float((r <= CLASS_I_RANK).mean() * 100) if len(r) else np.nan
            rows.append((a, len(samples), len(peps), int(sum(psm_by_sample[s] for s in samples)), round(pct, 1)))
    else:
        for a in alleles:
            samples = allele_samples[a]
            peps = sorted({p for s in samples for p in per_sample_peps[s]})
            r = nmii_ranks(peps, to_nmii(a))
            r = r[~np.isnan(r)]
            pct = float((r <= CLASS_II_RANK).mean() * 100) if len(r) else np.nan
            rows.append((a, len(samples), len(peps), int(sum(psm_by_sample[s] for s in samples)), round(pct, 1)))
            print(f"  {a}: {pct:.1f}% binders ({len(peps)} peptides)", flush=True)

    thr = CLASS_I_RANK if cls == "I" else CLASS_II_RANK
    df = pd.DataFrame(rows, columns=["allele", "n_samples", "n_unique_peptides", "n_psms", f"pct_binders_rank{thr:g}"])
    df.to_csv(out, sep="\t", index=False)
    print(df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
