"""Add MHCflurry presentation percentile to the class-I predictor table (independent class-I predictor).

Step 2 of the class-I robustness check. MHCflurry (Class1PresentationPredictor) is an independent method
from NetMHCpan (different training data + neural architecture), so agreement on the de novo model ranking
is evidence the ranking is not a NetMHCpan artifact. For each sample it scores the peptides against the
sample's own A/B/C genotype and keeps the best (lowest) presentation percentile.

Runs in the MHCflurry pixi environment (no repo deps):
    pixi run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml -e mhcflurry python \\
        experiments/immunopeptidomics/hla_1/add_mhcflurry_ranks.py [in.parquet] [gt.parquet] [out.parquet]
"""

import os
import stat
import sys
import tempfile

import pandas as pd
from mhcflurry import Class1PresentationPredictor

BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench"
DEFAULT_IN = f"{BENCH}/classI_predictors.parquet"
DEFAULT_GT = f"{BENCH}/pxd6939_hla1_gt.parquet"
DEFAULT_OUT = f"{BENCH}/classI_predictors_mf.parquet"


def _mf_allele(allele: str) -> str:
    """``A*01:01`` -> ``HLA-A*01:01`` (MHCflurry allele string)."""
    return f"HLA-{allele}"


def main() -> None:
    in_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_IN
    gt_path = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_GT
    out_path = sys.argv[3] if len(sys.argv) > 3 else DEFAULT_OUT

    df = pd.read_parquet(in_path)
    gt = pd.read_parquet(gt_path)
    samp_alleles = {s: str(g["hla"].iloc[0]).split(";") for s, g in gt.groupby("sample")}

    predictor = Class1PresentationPredictor.load()
    df["mf_pct"] = pd.NA
    for sample in sorted(df["sample"].unique()):
        mask = df["sample"] == sample
        peptides = df.loc[mask, "peptide"].astype(str).unique().tolist()
        alleles = [_mf_allele(a) for a in samp_alleles[sample]]
        pred = predictor.predict(peptides=peptides, alleles={sample: alleles}, verbose=0)
        rank_map = dict(zip(pred["peptide"].astype(str), pred["presentation_percentile"], strict=False))
        df.loc[mask, "mf_pct"] = df.loc[mask, "peptide"].astype(str).map(rank_map)
        covered = df.loc[mask, "mf_pct"].notna().mean()
        print(f"{sample}: {len(peptides):,} peptides, mf_pct coverage {covered:.1%}", flush=True)

    df["mf_pct"] = pd.to_numeric(df["mf_pct"], errors="coerce")
    # Published through a sibling temp file + os.replace, not written in place: render_panels.sbatch reads
    # this parquet, and a bare to_parquet onto the live path let a render observe a truncated file and
    # abort every panel after it under `set -e`. Inlined rather than importing shared/atomic_io.py because
    # this step runs in the isolated MHCflurry pixi environment, which has no repo dependencies. The temp
    # file must be a sibling: os.replace is atomic only within a filesystem, and /tmp is node-local.
    # os.replace carries the temp file's mode onto the target and mkstemp creates 0600, which would leave
    # this table group-unreadable where the in-place write kept 0664, so the mode is carried over.
    out_dir = os.path.dirname(out_path) or "."
    if os.path.exists(out_path):
        mode = stat.S_IMODE(os.stat(out_path).st_mode)
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    fd, tmp = tempfile.mkstemp(dir=out_dir, prefix=f".{os.path.basename(out_path)}.", suffix=".parquet")
    os.close(fd)
    try:
        df.to_parquet(tmp, index=False)
        os.chmod(tmp, mode)
        os.replace(tmp, out_path)
    except BaseException:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise
    print(f"wrote {len(df):,} rows -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
