"""Multi-allelic (DR best-rank) binder validation for PXD006939-II.

Each sample has 1-2 DRB1 alleles. A peptide is scored against ALL of the sample's DR alleles with both
MixMHC2pred-2.0 and NetMHCIIpan-4.3; the binder %rank is the BEST (min) across alleles. Compares GT (search),
de-novo-novel-confident, and a shuffled decoy per sample.
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

from experiments.immunopeptidomics.shared.atomic_io import write_csv_atomic

sys.path.insert(0, os.path.dirname(__file__))
import binder_validation as bv


def norm_allele(a: str) -> str:
    return a.replace("*", "_").replace(":", "")  # DRB1*04:04 -> DRB1_0404


def best_rank(peps: list[str], allele_tags: list[str], predictor: str) -> np.ndarray:
    """Min %rank across the sample's alleles. predictor in {'mix','nmii'}."""
    peps = [p for p in peps if 9 <= len(p) <= 25 and p.isalpha()]
    if not peps:
        return np.array([])
    mins = np.full(len(peps), np.inf)
    ran = False
    for tag in allele_tags:
        al = bv.to_mix_allele(tag) if predictor == "mix" else bv.to_nmii_allele(tag)
        if not al:
            continue
        r = bv.run_mix(peps, al) if predictor == "mix" else bv.run_nmii(peps, al)
        if len(r) == len(peps):
            mins = np.minimum(mins, np.nan_to_num(r, nan=np.inf))
            ran = True
    if not ran:
        raise RuntimeError(f"{predictor} produced no ranks for {len(peps)} peptides across {allele_tags}")
    return mins


def _load_predictions(pred_dir: str, raw_to_sample: dict) -> pd.DataFrame:
    """Load top-beam predictions and reject inputs that cannot be scored."""
    frames = []
    for path in glob.glob(f"{pred_dir}/*_predictions.csv"):
        frame = pd.read_csv(
            path,
            usecols=lambda column: (
                column in ("spec_idx", "score", "beam_rank", "peptide_prediction_detokenized_unmodified")
            ),
        )
        frame["rawbase"] = os.path.basename(path)[: -len("_predictions.csv")]
        frames.append(frame)
    if not frames:
        raise RuntimeError(f"no prediction CSVs found under {pred_dir}")

    predictions = pd.concat(frames, ignore_index=True)
    if "beam_rank" in predictions:
        predictions = predictions[predictions["beam_rank"] == 0]
    if predictions.empty:
        raise RuntimeError(f"prediction CSVs under {pred_dir} contain no top-beam rows")
    predictions["sample"] = predictions["rawbase"].map(raw_to_sample)
    predictions["pep_il"] = (
        predictions["peptide_prediction_detokenized_unmodified"].astype(str).str.upper().str.replace("I", "L")
    )
    predictions["score"] = pd.to_numeric(predictions["score"], errors="coerce")

    mapped = predictions["sample"].notna()
    if not mapped.any():
        raise RuntimeError(f"prediction CSVs under {pred_dir} do not match any ground-truth rawbase")
    finite_score = np.isfinite(predictions["score"])
    if not (mapped & finite_score).any():
        raise RuntimeError(f"predictions matching ground truth under {pred_dir} contain no finite scores")
    scoreable = predictions["pep_il"].str.len().between(9, 25) & predictions["pep_il"].str.isalpha()
    if not (mapped & finite_score & scoreable).any():
        raise RuntimeError(f"predictions matching ground truth under {pred_dir} contain no scoreable peptides")
    return predictions


def _score_sample(
    gt: pd.DataFrame,
    predictions: pd.DataFrame,
    sample: str,
    alleles: list[str],
) -> dict:
    """Build one sample's multi-allelic binder row."""
    if not alleles:
        raise RuntimeError(f"ground-truth sample {sample} has no DR alleles")
    gt_peps = gt.loc[gt["sample"] == sample, "pep_il"].unique().tolist()
    gtset = set(gt_peps)
    sample_predictions = predictions[predictions["sample"] == sample]
    novel = []
    if len(sample_predictions):
        threshold = sample_predictions["score"].quantile(0.75)
        novel = (
            sample_predictions[
                (~sample_predictions["pep_il"].isin(gtset)) & (sample_predictions["score"] >= threshold)
            ]["pep_il"]
            .unique()
            .tolist()
        )
    decoy = bv.shuffle_decoy(gt_peps[:3000], seed=abs(hash(sample)) % (2**31))
    row = {"sample": sample, "dr": ";".join(alleles), "n_gt": len(gt_peps), "n_novel": len(novel)}
    for predictor in ("mix", "nmii"):
        for name, peptides in (("GT", gt_peps[:5000]), ("DNnovel", novel[:5000]), ("decoy", decoy)):
            fractions = bv.binder_fracs(best_rank(peptides, alleles, predictor))
            row[f"{predictor}_{name}_le5"] = fractions["le5"]
    print(
        f"{sample:10s} mixGT={row['mix_GT_le5']} mixNovel={row['mix_DNnovel_le5']} "
        f"mixDecoy={row['mix_decoy_le5']} | nmiiNovel={row['nmii_DNnovel_le5']} "
        f"nmiiDecoy={row['nmii_decoy_le5']}",
        flush=True,
    )
    return row


def _print_weighted_means(results: pd.DataFrame) -> None:
    print("\n=== WEIGHTED MEANS (le5) ===")
    columns = ["mix_GT_le5", "mix_DNnovel_le5", "mix_decoy_le5", "nmii_DNnovel_le5", "nmii_decoy_le5"]
    for column in columns:
        print(f"  {column}: {results[column].mean():.3f}")


def main() -> None:
    gt_path, pred_dir, out_csv = sys.argv[1], sys.argv[2], sys.argv[3]
    gt = pd.read_parquet(gt_path)
    gt["pep_il"] = gt["peptide_unmod"].str.upper().str.replace("I", "L")
    raw_to_sample = gt.drop_duplicates("rawbase").set_index("rawbase")["sample"].to_dict()
    sample_alleles = {
        sample: [norm_allele(allele) for allele in typing.split(";") if allele]
        for sample, typing in gt.drop_duplicates("sample")[["sample", "dr"]].to_numpy()
    }
    predictions = _load_predictions(pred_dir, raw_to_sample)

    rows = [
        _score_sample(gt, predictions, sample, sample_alleles.get(sample, []))
        for sample in sorted(gt["sample"].dropna().unique())
    ]
    results = pd.DataFrame(rows)
    if results.empty:
        raise RuntimeError("no PXD006939-II samples were scored")
    write_csv_atomic(results, out_csv)
    _print_weighted_means(results)


if __name__ == "__main__":
    main()
