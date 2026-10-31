"""Load standardized backbone predictions for HLA motif analyses."""

from pathlib import Path

import pandas as pd

from experiments.benchmark.evaluation import ENTRY_KEYS
from experiments.immunopeptidomics.shared.input_evidence import entry_keys, reference_annotations


def load_top_beam(path: str | Path) -> pd.DataFrame:
    """Read one formatted top prediction per prepared entry without native parsing."""
    frame = pd.read_parquet(path)
    required = {*ENTRY_KEYS, "rawbase", "scan", "pep_pred", "score", "emitted", "valid", "pred_masses"}
    if not required <= set(frame):
        raise ValueError(f"normalized prediction table is missing {sorted(required - set(frame))}")
    entry_keys(frame)
    if not frame[["emitted", "valid"]].isin([True, False]).all().all():
        raise ValueError("emitted and valid must be explicit boolean flags")
    if (frame.valid & ~frame.emitted).any():
        raise ValueError("an abstention cannot have a valid predicted backbone")
    if not frame.loc[frame.valid, "pep_pred"].str.fullmatch(r"[ACDEFGHKLMNPQRSTVWY]+").all():
        raise ValueError("valid backbones must be nonempty and I/L-normalized")
    if not frame.loc[~frame.valid, "pep_pred"].eq("").all():
        raise ValueError("invalid predictions must have no matchable backbone")
    frame["score"] = pd.to_numeric(frame.score, errors="raise")
    return frame


def load_labels(gt_parquet: str) -> pd.DataFrame:
    """One record per retained reference PSM.

    Parameters
    ----------
    gt_parquet : str
        Prepared reference Parquet with acquisition identity and sample annotations.

    Returns
    -------
    pd.DataFrame
        Columns ``rawbase``, ``scan``, ``sample``, ``peptide_unmod`` (raw GT sequence, needed to join
        binding-predictor tables), ``pep_gt`` (I/L-merged, for grouping) and ``nAA``.
    """
    gt = reference_annotations(pd.read_parquet(gt_parquet))
    gt["pep_gt"] = gt["peptide_unmod"].fillna("").astype(str).str.upper().str.replace("I", "L", regex=False)
    lab = gt[[*ENTRY_KEYS, "rawbase", "scan", "sample", "peptide_unmod", "pep_gt"]].copy()
    lab["nAA"] = lab["pep_gt"].str.len()
    return lab
