"""Add MHCnuggets class-II ic50 per DRB1 allele (independent predictor for class-II robustness).

Runs in the MHCnuggets pixi environment, one allele per call:
    pixi run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml -e mhcnuggets python \\
        experiments/immunopeptidomics/hla_2/add_mhcnuggets_ii.py <allele> <out_dir> [base]
"""

import sys
import tempfile
from pathlib import Path

import pandas as pd
from mhcnuggets.src.predict import predict

BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench"


def _mn_allele(allele: str) -> str:
    """``DRB1*11:01`` -> ``HLA-DRB101:01`` (MHCnuggets class-II allele string)."""
    return "HLA-" + allele.replace("*", "")


def main() -> None:
    allele, out_dir = sys.argv[1], Path(sys.argv[2])
    base = sys.argv[3] if len(sys.argv) > 3 else f"{BENCH}/nmii_cores.parquet"

    df = pd.read_parquet(base)
    peptides = df.loc[df["allele"] == allele, "peptide"].astype(str).unique().tolist()
    peptides = [p for p in peptides if 9 <= len(p) <= 25 and p.isalpha()]

    ic50: dict[str, float] = {}
    with tempfile.TemporaryDirectory() as td:
        pep_file = f"{td}/pep.txt"
        Path(pep_file).write_text("\n".join(peptides) + "\n", encoding="utf-8")
        out_csv = f"{td}/out.csv"
        try:
            predict(class_="II", peptides_path=pep_file, mhc=_mn_allele(allele), output=out_csv)
        except Exception as exc:  # noqa: BLE001 - unsupported allele: leave NaN
            sys.stderr.write(f"{allele}: mhcnuggets-II failed ({exc})\n")
        if Path(out_csv).exists():
            res = pd.read_csv(out_csv)
            ic50 = dict(zip(res["peptide"].astype(str), pd.to_numeric(res["ic50"], errors="coerce"), strict=False))

    out = pd.DataFrame({"peptide": peptides})
    out["mhcnuggets_ic50"] = out["peptide"].map(ic50).astype(float)
    out["allele"] = allele
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"mhcnuggets_ii_{_mn_allele(allele).replace(':', '')}.parquet"
    out.to_parquet(out_path, index=False)
    print(
        f"{allele}: wrote {len(out):,} rows ({out['mhcnuggets_ic50'].notna().mean():.1%} covered) -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
