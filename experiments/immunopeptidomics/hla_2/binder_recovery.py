"""Per-allele binder-production scoring of one model's CAPTAn HLA-II predictions with NetMHCIIpan-4.3.

For each scored allele, the model's unique valid top-beam predictions ON GT-LABELED SPECTRA are scored
with NetMHCIIpan-4.3 (%Rank_EL). Restricting to labeled spectra (inner join on rawbase + spec_idx==scan,
the key eval.py uses) is essential: AlphaNovo predicts on all ~6M MS2 while the external models ran only
on the ~0.7M MGF-exported subset, so scoring *all* predictions would penalise AlphaNovo for the non-HLA
junk spectra it also decodes. On the shared labeled set every model is compared on the same real HLA-II
ligand spectra. We report, per allele, how many / what fraction are predicted binders at %rank <= 2/5/10 --
the "binder production" side of the logo_binder_counts analog. Ground-truth recovery and the rest of
the metric suite come from eval_<model>_per_allele.csv; this script only adds the binder fractions.

Alleles are scored concurrently (each NetMHCIIpan call gets an isolated TMPDIR). Run on SLURM only;
NETMHCIIPAN_HOME must point at the netMHCIIpan-4.3 install.
"""

import glob
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from binder_validation import to_nmii_allele

IMMUNO = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics"
GT_PATH = f"{IMMUNO}/monoallelic_bench/captan_gt.parquet"
PRED_DIRS = {
    "alphanovo": f"{IMMUNO}/monoallelic_bench/predictions/captan",
    "casanovo": f"{IMMUNO}/external_bench/captan/predictions/casanovo",
    "instanovo": f"{IMMUNO}/external_bench/captan/predictions/instanovo",
    "instanovoplus": f"{IMMUNO}/external_bench/captan/predictions/instanovoplus",
    "modanovo": f"{IMMUNO}/external_bench/captan/predictions/modanovo",
    "primenovo": f"{IMMUNO}/external_bench/captan/predictions/primenovo",
}
PRED_COL = "peptide_prediction_detokenized_unmodified"
NMII = os.environ["NETMHCIIPAN_HOME"]  # fail loudly if unset
CAP = 20000  # bound worst-case NetMHCIIpan runtime per cell; most alleles are well under this
WORKERS = int(os.environ.get("NMII_WORKERS", "6"))


def nmii_ranks(peptides: list[str], allele: str) -> np.ndarray:
    """%Rank_EL for each peptide (NaN dropped). Isolated TMPDIR so calls are concurrency-safe."""
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]
    if not peptides:
        return np.array([])
    with tempfile.TemporaryDirectory() as td:
        inp, xls = f"{td}/in.txt", f"{td}/out.xls"
        with open(inp, "w") as f:
            f.write("\n".join(peptides) + "\n")
        env = {**os.environ, "TMPDIR": td}
        subprocess.run(  # noqa: S603
            [f"{NMII}/netMHCIIpan", "-f", inp, "-inptype", "1", "-a", allele, "-xls", "-xlsfile", xls],
            capture_output=True,
            text=True,
            check=False,
            env=env,
        )
        if not os.path.exists(xls):
            return np.array([])
        d = pd.read_csv(xls, sep="\t", skiprows=2)
        col = next(
            (c for c in d.columns if c.lower().startswith("rank") and "el" in c.lower()),
            next((c for c in d.columns if c.lower().startswith("rank")), None),
        )
        return pd.to_numeric(d[col], errors="coerce").to_numpy() if col else np.array([])


def load_preds(model: str) -> pd.DataFrame:
    frames = []
    for f in glob.glob(f"{PRED_DIRS[model]}/*_predictions.csv"):
        d = pd.read_csv(f, usecols=lambda c: c in (PRED_COL, "spec_idx", "beam_rank"))
        if "beam_rank" in d:
            d = d[d["beam_rank"] == 0]
        d = d.rename(columns={PRED_COL: "pep", "spec_idx": "scan"})
        d["rawbase"] = os.path.basename(f)[: -len("_predictions.csv")]
        frames.append(d[["rawbase", "scan", "pep"]])
    return pd.concat(frames, ignore_index=True)


def score_allele(tag: str, peps: list[str]) -> dict | None:
    nm = to_nmii_allele(tag)
    if nm is None:
        return None
    ranks = nmii_ranks(peps, nm)
    r = ranks[~np.isnan(ranks)]
    n = len(r)
    row = {"allele": tag, "nmii_allele": nm, "n_unique": len(peps), "n_scored": n}
    for thr in (2, 5, 10):
        row[f"n_le{thr}"] = int((r <= thr).sum()) if n else 0
        row[f"frac_le{thr}"] = round(float((r <= thr).mean()), 4) if n else float("nan")
    print(f"  {tag:18s} {nm:26s} n={n:>6d} frac_le5={row['frac_le5']}", flush=True)
    return row


def main() -> None:
    model, out_csv = sys.argv[1], sys.argv[2]
    gt = pd.read_parquet(GT_PATH, columns=["rawbase", "scan", "allele"]).drop_duplicates(["rawbase", "scan"])
    alleles = sorted(gt["allele"].unique())

    preds = load_preds(model)
    preds["pep"] = preds["pep"].astype(str).str.upper()
    m = preds.merge(gt, on=["rawbase", "scan"], how="inner")  # restrict to GT-labeled spectra
    rng = np.random.default_rng(0)

    peps_by_allele = {}
    for tag in alleles:
        u = m.loc[m["allele"] == tag, "pep"].dropna().unique()
        u = [p for p in u if p.isalpha() and 9 <= len(p) <= 25]
        if len(u) > CAP:
            u = list(rng.choice(u, CAP, replace=False))
        peps_by_allele[tag] = u

    print(f"=== {model}: scoring {len(alleles)} alleles with NetMHCIIpan ({WORKERS} workers) ===", flush=True)
    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        rows = [r for r in ex.map(lambda t: score_allele(t, peps_by_allele[t]), alleles) if r]
    df = pd.DataFrame(rows)
    df.insert(0, "model", model)
    df.to_csv(out_csv, index=False)
    print(f"wrote {len(df)} rows -> {out_csv}", flush=True)


if __name__ == "__main__":
    main()
