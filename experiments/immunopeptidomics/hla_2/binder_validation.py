"""Validate de novo HLA-II predictions with MixMHC2pred-2.0 binder %rank.

Mono-allelic ⇒ each run has one allele, so binding is scored against that single allele (no
deconvolution). Per allele we compare the binder fraction of four peptide sets:
  - GT      : Spectrum Mill search peptides (reference; should be strong binders)
  - DN_rec  : de novo predictions that match a GT peptide (recovered)
  - DN_novel: confident de novo predictions NOT in GT (the question — are they real ligands?)
  - decoy   : residue-shuffled GT peptides (length/composition-matched null)
Binder = %Rank_best <= threshold (report 2 / 5 / 10).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd

MIX_DIR = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/mixmhc2pred_2.0/release"
MIX_BIN = f"{MIX_DIR}/MixMHC2pred_unix"
PWMDEF = f"{MIX_DIR}/PWMdef"
GENE = {"DRB": "DRB1", "DRA": "DRA1", "DQB": "DQB1", "DQA": "DQA1", "DPB": "DPB1", "DPA": "DPA1"}


def to_mix_allele(tag: str) -> str | None:
    """`DRB0411_DRA0101`->`DRB1_04_11`; `DQB0302_DQA0301`->`DQA1_03_01__DQB1_03_02`;
    `DPB0901_DPA0201`->`DPA1_02_01__DPB1_09_01`. Returns None for KO/unparseable/unsupported."""
    if "KO" in tag.upper():
        return None
    chains = {}
    # handles CAPTAn `DRB0411`/`DQB0302_DQA0301` and Abelin `DRB1_1601`/`DPB1_0201_DPA1_0103`
    for m in re.finditer(r"(D[RQP][AB])(\d?)[_-]?(\d{2})(\d{2})", tag.upper()):
        gene = f"{m.group(1)}{m.group(2) or '1'}"  # DRB1 / DRB5 / DQA1 ...
        chains[m.group(1)] = f"{gene}_{m.group(3)}_{m.group(4)}"
    if "DRB" in chains:
        allele = chains["DRB"]  # DR: beta only (DRA monomorphic)
    elif "DQA" in chains and "DQB" in chains:
        allele = f"{chains['DQA']}__{chains['DQB']}"
    elif "DPA" in chains and "DPB" in chains:
        allele = f"{chains['DPA']}__{chains['DPB']}"
    else:
        return None
    return allele if os.path.exists(f"{PWMDEF}/{allele}.txt") else None


def run_mix(peptides: list[str], allele: str) -> np.ndarray:
    """Return %Rank_best for each peptide (NaN if dropped)."""
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]
    if not peptides:
        return np.array([])
    with tempfile.TemporaryDirectory() as td:
        inp, out = f"{td}/in.txt", f"{td}/out.txt"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        r = subprocess.run(  # noqa: S603
            [MIX_BIN, "-i", inp, "-o", out, "-a", allele, "--no_context"],
            capture_output=True,
            text=True,
            cwd=MIX_DIR,
            check=False,
        )
        if not os.path.exists(out):
            sys.stderr.write(f"[{allele}] mix failed: {r.stderr[-300:]}\n")
            return np.array([])
        d = pd.read_csv(out, sep="\t", comment="#")
        return pd.to_numeric(d["%Rank_best"], errors="coerce").to_numpy()


NMII_HOME = os.environ.get("NETMHCIIPAN_HOME", "")  # set to the netMHCIIpan-4.3 install dir to also run it


def to_nmii_allele(tag: str) -> str | None:
    """MixMHC2pred->NetMHCIIpan allele naming: DR `DRB1_0411`; DQ `HLA-DQA10301-DQB10302`;
    DP `HLA-DPA10201-DPB10901`."""
    mix = to_mix_allele(tag)
    if mix is None:
        return None
    if mix.startswith("DRB"):
        p = mix.split("_")  # ['DRB1','04','11']
        return f"{p[0]}_{p[1]}{p[2]}"  # DRB1_0411
    a, b = mix.split("__")  # e.g. DQA1_03_01 , DQB1_03_02
    return f"HLA-{a.replace('_', '')}-{b.replace('_', '')}"  # HLA-DQA10301-DQB10302


def run_nmii(peptides: list[str], allele: str) -> np.ndarray:
    """%Rank_EL from NetMHCIIpan-4.3 (opt-in via NETMHCIIPAN_HOME). Untested until the DTU binary is
    present — verify the rank column name against your version (`%Rank_EL` vs `Rank`)."""
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]
    if not peptides or not NMII_HOME:
        return np.array([])
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        subprocess.run(  # noqa: S603
            [f"{NMII_HOME}/netMHCIIpan", "-f", inp, "-inptype", "1", "-a", allele, "-xls", "-xlsfile", xls],
            capture_output=True,
            text=True,
            check=False,
        )
        if not os.path.exists(xls):
            return np.array([])
        d = pd.read_csv(xls, sep="\t", skiprows=2)  # skip the '#cmd' line + the allele-name row
        col = next(
            (c for c in d.columns if c.lower().startswith("rank") and "el" in c.lower()),
            next((c for c in d.columns if c.lower().startswith("rank")), None),
        )
        return pd.to_numeric(d[col], errors="coerce").to_numpy() if col else np.array([])


def binder_fracs(ranks: np.ndarray) -> dict:
    r = ranks[~np.isnan(ranks)]
    n = len(r)
    return {
        "n": n,
        "le2": round((r <= 2).mean(), 3) if n else float("nan"),
        "le5": round((r <= 5).mean(), 3) if n else float("nan"),
        "le10": round((r <= 10).mean(), 3) if n else float("nan"),
    }


def shuffle_decoy(peps: list[str], seed: int) -> list[str]:
    rng = np.random.default_rng(seed)
    out = []
    for p in peps:
        a = list(p)
        rng.shuffle(a)
        out.append("".join(a))
    return out


def main() -> None:
    gt_path, pred_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    only = sys.argv[4] if len(sys.argv) > 4 else None
    gt = pd.read_parquet(gt_path)
    gt["pep_il"] = gt["peptide_unmod"].str.upper().str.replace("I", "L")
    raw2allele = gt.drop_duplicates("rawbase").set_index("rawbase")["allele"].to_dict()

    # load predictions, map allele, top-beam only
    frames = []
    import glob  # noqa: PLC0415

    for f in glob.glob(f"{pred_dir}/*_predictions.csv"):
        d = pd.read_csv(
            f, usecols=lambda c: c in ("spec_idx", "score", "beam_rank", "peptide_prediction_detokenized_unmodified")
        )
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d)
    preds = pd.concat(frames, ignore_index=True)
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    preds["allele"] = preds["rawbase"].map(raw2allele)
    preds["pep_il"] = preds["peptide_prediction_detokenized_unmodified"].astype(str).str.upper().str.replace("I", "L")
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")

    rows = []
    alleles = [only] if only else sorted(gt["allele"].unique())
    for tag in alleles:
        mix = to_mix_allele(tag)
        if mix is None:
            continue
        gt_peps = gt.loc[gt["allele"] == tag, "pep_il"].unique().tolist()
        gtset = set(gt_peps)
        p = preds[preds["allele"] == tag]
        if len(p):
            thr = p["score"].quantile(0.75)
            novel = p[(~p["pep_il"].isin(gtset)) & (p["score"] >= thr)]["pep_il"].unique().tolist()
            rec = p[p["pep_il"].isin(gtset)]["pep_il"].unique().tolist()
        else:
            novel, rec = [], []
        decoy = shuffle_decoy(gt_peps[:3000], seed=abs(hash(tag)) % (2**31))
        row = {
            "allele": tag,
            "mix_allele": mix,
            **{f"GT_{k}": v for k, v in binder_fracs(run_mix(gt_peps[:5000], mix)).items()},
            **{f"DNrec_{k}": v for k, v in binder_fracs(run_mix(rec[:5000], mix)).items()},
            **{f"DNnovel_{k}": v for k, v in binder_fracs(run_mix(novel[:5000], mix)).items()},
            **{f"decoy_{k}": v for k, v in binder_fracs(run_mix(decoy, mix)).items()},
        }
        if NMII_HOME:
            nm = to_nmii_allele(tag)
            if nm:
                row.update({f"nmii_GT_{k}": v for k, v in binder_fracs(run_nmii(gt_peps[:5000], nm)).items()})
                row.update({f"nmii_DNnovel_{k}": v for k, v in binder_fracs(run_nmii(novel[:5000], nm)).items()})
                row.update({f"nmii_decoy_{k}": v for k, v in binder_fracs(run_nmii(decoy, nm)).items()})
        rows.append(row)
        print(
            f"{tag:18s} {mix:26s} GT5={row['GT_le5']} DNnovel5={row['DNnovel_le5']} "
            f"decoy5={row['decoy_le5']} (n_novel={row['DNnovel_n']})",
            flush=True,
        )
    res = pd.DataFrame(rows)
    res.to_csv(out_csv, index=False)
    if len(res):
        print("\n=== WEIGHTED MEANS (le5) ===")
        for c in ["GT_le5", "DNrec_le5", "DNnovel_le5", "decoy_le5"]:
            print(f"  {c}: {res[c].mean():.3f}")


if __name__ == "__main__":
    main()
