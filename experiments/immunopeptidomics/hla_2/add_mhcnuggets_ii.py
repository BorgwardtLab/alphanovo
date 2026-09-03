"""Add MHCnuggets class-II ic50 per DRB1 allele (independent predictor for class-II robustness).

Runs in the MHCnuggets pixi environment, one allele per call:
    pixi run --manifest-path experiments/immunopeptidomics/envs/mhc_predictors/pixi.toml -e mhcnuggets python -m \\
        experiments.immunopeptidomics.hla_2.add_mhcnuggets_ii <allele> <out_dir> [base]
"""

import argparse
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd
from mhcnuggets.src.predict import predict

from experiments.immunopeptidomics.shared.atomic_io import write_parquet_atomic

BENCH = "/fs/pool/pool-mann-borgwardt/alphanovo/immunopeptidomics/pxd6939_bench"
ALLELE_REGISTRY = Path(__file__).with_name("drb1_alleles_pxd6939.txt")


def _mn_allele(allele: str) -> str:
    """``DRB1*11:01`` -> ``HLA-DRB101:01`` (MHCnuggets class-II allele string)."""
    return "HLA-" + allele.replace("*", "")


def _registered_alleles() -> frozenset[str]:
    """Load the DRB1 alleles registered for the PXD006939 class-II campaign."""
    alleles = [line.strip() for line in ALLELE_REGISTRY.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not alleles:
        raise ValueError(f"allele registry is empty: {ALLELE_REGISTRY}")
    if len(alleles) != len(set(alleles)):
        raise ValueError(f"allele registry contains duplicates: {ALLELE_REGISTRY}")
    return frozenset(alleles)


def _requested_peptides(base: str | Path, allele: str) -> list[str]:
    """Load the nonempty, length-supported peptide set for one registered allele.

    Parameters
    ----------
    base : str or Path
        Parquet table containing ``allele`` and ``peptide`` columns.
    allele : str
        DRB1 allele requested by the array task.

    Returns
    -------
    list of str
        Unique peptides in source-table order.
    """
    if allele not in _registered_alleles():
        raise ValueError(f"allele is not registered for this campaign: {allele}")

    frame = pd.read_parquet(base)
    required = {"allele", "peptide"}
    missing = sorted(required - set(frame.columns))
    if missing:
        raise ValueError(f"{base} lacks required columns: {missing}")

    peptides = frame.loc[frame["allele"] == allele, "peptide"].dropna().astype(str).unique().tolist()
    peptides = [peptide for peptide in peptides if 9 <= len(peptide) <= 25 and peptide.isalpha()]
    if not peptides:
        raise ValueError(f"no supported peptides found for registered allele {allele} in {base}")
    return peptides


def _predict_ic50(peptides: list[str], allele: str) -> pd.DataFrame:
    """Run MHCnuggets and validate one complete, positive IC50 per input peptide."""
    if not peptides:
        raise ValueError(f"cannot predict an empty peptide set for {allele}")

    with tempfile.TemporaryDirectory() as temp_dir:
        peptide_path = Path(temp_dir) / "peptides.txt"
        peptide_path.write_text("\n".join(peptides) + "\n", encoding="utf-8")
        output_path = Path(temp_dir) / "predictions.csv"
        predict(class_="II", peptides_path=str(peptide_path), mhc=_mn_allele(allele), output=str(output_path))
        if not output_path.is_file():
            raise RuntimeError(f"MHCnuggets did not produce output for {allele}: {output_path}")
        predictions = pd.read_csv(output_path)

    required = {"peptide", "ic50"}
    missing = sorted(required - set(predictions.columns))
    if missing:
        raise ValueError(f"MHCnuggets output for {allele} lacks required columns: {missing}")

    predicted_peptides = predictions["peptide"].astype(str)
    if predicted_peptides.duplicated().any():
        duplicates = sorted(predicted_peptides[predicted_peptides.duplicated(keep=False)].unique())
        raise ValueError(f"MHCnuggets output for {allele} contains duplicate peptides: {duplicates}")
    expected = set(peptides)
    observed = set(predicted_peptides)
    if observed != expected:
        missing_peptides = sorted(expected - observed)
        unexpected_peptides = sorted(observed - expected)
        raise ValueError(
            f"MHCnuggets peptide coverage mismatch for {allele}: "
            f"missing={missing_peptides}, unexpected={unexpected_peptides}"
        )

    ic50_values = pd.to_numeric(predictions["ic50"], errors="raise").astype(float)
    ic50_array = ic50_values.to_numpy()
    invalid = ~np.isfinite(ic50_array) | (ic50_array <= 0)
    if invalid.any():
        bad_peptides = predicted_peptides[invalid].tolist()
        raise ValueError(f"MHCnuggets output for {allele} has non-finite or non-positive ic50: {bad_peptides}")

    score_by_peptide = dict(zip(predicted_peptides, ic50_values, strict=True))
    output = pd.DataFrame({"peptide": peptides})
    output["mhcnuggets_ic50"] = output["peptide"].map(score_by_peptide).astype(float)
    if not output["mhcnuggets_ic50"].notna().any():
        raise ValueError(f"MHCnuggets output for {allele} has zero peptide coverage")
    if not output["mhcnuggets_ic50"].notna().all():
        raise ValueError(f"MHCnuggets output for {allele} has partial peptide coverage")
    return output


def build(allele: str, out_dir: str | Path, base: str | Path) -> Path:
    """Validate and atomically publish one MHCnuggets class-II allele part."""
    peptides = _requested_peptides(base, allele)
    output = _predict_ic50(peptides, allele)
    output["allele"] = allele
    out_path = Path(out_dir) / f"mhcnuggets_ii_{_mn_allele(allele).replace(':', '')}.parquet"
    write_parquet_atomic(output, out_path)
    print(f"{allele}: wrote {len(output):,} rows (100.0% covered) -> {out_path}", flush=True)
    return out_path


def main() -> None:
    """Parse one array task and build its validated predictor part."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("allele")
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("base", nargs="?", default=f"{BENCH}/nmii_cores.parquet")
    args = parser.parse_args()
    build(args.allele, args.out_dir, args.base)


if __name__ == "__main__":
    main()
