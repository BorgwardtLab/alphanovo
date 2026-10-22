"""Load standardized backbone predictions for HLA motif and novelty analyses."""

from pathlib import Path

import pandas as pd
from loguru import logger

from experiments.immunopeptidomics.shared.input_evidence import spectrum_keys

AA_ONLY = r"^[ACDEFGHIKLMNPQRSTVWY]+$"


def load_top_beam(path: str | Path) -> pd.DataFrame:
    """Read one formatted top prediction per spectrum without native model parsing."""
    frame = pd.read_parquet(path)
    required = {"rawbase", "scan", "pep_pred", "score", "emitted", "valid", "pred_masses"}
    if not required <= set(frame):
        raise ValueError(f"normalized prediction table is missing {sorted(required - set(frame))}")
    if len(spectrum_keys(frame)) != len(frame):
        raise ValueError("normalized predictions repeat a spectrum")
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
    """One row per labelled spectrum.

    Parameters
    ----------
    gt_parquet : str
        Ground-truth parquet with ``rawbase``, ``scan``, ``peptide_unmod``, ``sample``.

    Returns
    -------
    pd.DataFrame
        Columns ``rawbase``, ``scan``, ``sample``, ``peptide_unmod`` (raw GT sequence, needed to join
        binding-predictor tables), ``pep_gt`` (I/L-merged, for grouping) and ``nAA``.
    """
    gt = pd.read_parquet(gt_parquet)
    gt["pep_gt"] = gt["peptide_unmod"].fillna("").astype(str).str.upper().str.replace("I", "L", regex=False)
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "sample", "peptide_unmod", "pep_gt"]].copy()
    lab["nAA"] = lab["pep_gt"].str.len()
    return lab


def novel_on_unidentified(
    preds: pd.DataFrame, lab: pd.DataFrame, length_range: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Select new peptide backbones on spectra unidentified by the search engine.

    Keep only searched runs, spectra without a search PSM, and standard-residue
    backbones absent from the complete search peptide set.

    Parameters
    ----------
    preds : pd.DataFrame
        Top-beam predictions returned by ``load_top_beam``.
    lab : pd.DataFrame
        Search-labelled spectra returned by ``load_labels``.
    length_range : tuple[int, int] or None
        Inclusive peptide-length bounds. Use the binding predictor's bounds when
        comparing this population with binding results.

    Returns
    -------
    pd.DataFrame
        Selected predictions with run, scan, backbone, confidence and sample fields.
        Empty if all predicted spectra already have search labels.
    """
    rawbase_sample = lab.drop_duplicates("rawbase").set_index("rawbase")["sample"]
    labelled_scans = set(zip(lab["rawbase"], lab["scan"], strict=True))
    made = preds[preds["rawbase"].isin(set(rawbase_sample.index)) & (preds["pep_pred"] != "")]
    scan_keys = pd.MultiIndex.from_arrays([made["rawbase"], made["scan"]])
    unidentified = made[~scan_keys.isin(labelled_scans)]
    novel = unidentified[~unidentified["pep_pred"].isin(set(lab["pep_gt"]))]
    sequences = novel["pep_pred"].str.match(AA_ONLY)
    if not sequences.all():
        logger.info(
            f"dropping {(~sequences).sum():,}/{len(novel):,} novel predictions "
            f"({novel.loc[~sequences, 'pep_pred'].nunique():,} peptides) carrying decoder tokens"
        )
    novel = novel[sequences].copy()
    if length_range is not None:
        lo, hi = length_range
        novel = novel[novel["pep_pred"].str.len().between(lo, hi)]
    novel["sample"] = novel["rawbase"].map(rawbase_sample)
    return novel
