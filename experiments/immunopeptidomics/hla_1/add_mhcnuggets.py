"""Add MHCnuggets class-I ic50 per sample (independent LSTM predictor for robustness).

MHCnuggets (Karchin lab) is an LSTM binding predictor, independent of NetMHCpan/MHCflurry/MixMHCpred.
Scores each peptide against the sample's A/B/C genotype and keeps the min (strongest) predicted ic50.
Runs in the isolated MHCnuggets env (no repo deps), one sample per call:

    pixi run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml -e mhcnuggets python \\
        experiments/immunopeptidomics/hla_1/add_mhcnuggets.py <sample> <out_dir> [base] [gt_parquet]
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
from mhcnuggets.src.predict import predict

BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_hla1_bench"


def _mn_allele(allele: str) -> str:
    """``A*01:01`` -> ``HLA-A01:01`` (MHCnuggets class-I allele string)."""
    return "HLA-" + allele.replace("*", "")


def main() -> None:
    sample, out_dir = sys.argv[1], Path(sys.argv[2])
    base = sys.argv[3] if len(sys.argv) > 3 else f"{BENCH}/classI_predictors.parquet"
    gt_parquet = sys.argv[4] if len(sys.argv) > 4 else f"{BENCH}/pxd6939_hla1_gt.parquet"

    gt = pd.read_parquet(gt_parquet)
    alleles = str(gt.loc[gt["sample"] == sample, "hla"].iloc[0]).split(";")
    df = pd.read_parquet(base)
    peptides = df.loc[df["sample"] == sample, "peptide"].astype(str).unique().tolist()
    peptides = [p for p in peptides if 8 <= len(p) <= 15 and p.isalpha()]

    best: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as td:
        pep_file = f"{td}/pep.txt"
        Path(pep_file).write_text("\n".join(peptides) + "\n", encoding="utf-8")
        for allele in alleles:
            out_csv = f"{td}/out_{allele.replace('*', '').replace(':', '')}.csv"
            try:
                predict(class_="I", peptides_path=pep_file, mhc=_mn_allele(allele), output=out_csv)
            except Exception as exc:  # noqa: BLE001 - unsupported allele / model issues: skip that allele
                sys.stderr.write(f"{sample}/{allele}: mhcnuggets failed ({exc}); skipping\n")
                continue
            if not Path(out_csv).exists():
                continue
            res = pd.read_csv(out_csv)
            for pep, ic50 in zip(res["peptide"].astype(str), pd.to_numeric(res["ic50"], errors="coerce"), strict=False):
                if pep not in best or ic50 < best[pep]:
                    best[pep] = ic50

    out = pd.DataFrame({"peptide": peptides})
    out["mhcnuggets_ic50"] = out["peptide"].map(best).astype(float)
    out["sample"] = sample
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"mhcnuggets_{sample}.parquet"
    out.to_parquet(out_path, index=False)
    print(
        f"{sample}: wrote {len(out):,} rows ({out['mhcnuggets_ic50'].notna().mean():.1%} covered) -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
