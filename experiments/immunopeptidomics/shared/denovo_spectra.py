"""Per-spectrum de novo tables for the PXD006939 figures: labelled spectra, top-beam predictions, metrics.

One loader per concept so the pooled length figure, the per-allele length grid and any future
spectrum-level panel share a single matching convention instead of re-deriving it. Matching follows
``shared/eval_model.py``: I/L-merged peptides, modifications stripped, top beam only, and the labelled set
restricted to the raw files a model actually produced predictions for (a skipped spectrum is a miss, not an
exclusion).
"""

import glob
import os

import pandas as pd
from loguru import logger

from experiments.immunopeptidomics.shared import eval as ev

# A decoder can emit its special tokens inside the peptide string (``AAAA<MASK>``, ``<UNK>GHVVLK``). Those
# are not sequences: they must never be counted as a peptide the model found, and no predictor can score
# them. ``I`` is allowed because ground-truth peptides are kept raw while de novo output is I/L-merged.
AA_ONLY = r"^[ACDEFGHIKLMNPQRSTVWY]+$"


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
        binding-predictor tables), ``pep_gt`` (I/L-merged, for matching) and ``nAA``.
    """
    gt = pd.read_parquet(gt_parquet)
    gt["pep_gt"] = gt["peptide_unmod"].map(ev.il)
    lab = gt.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "sample", "peptide_unmod", "pep_gt"]].copy()
    lab["nAA"] = lab["pep_gt"].str.len()
    return lab


def has_predictions(pred_dir: str) -> bool:
    """Whether ``pred_dir`` holds any prediction CSVs for :func:`load_top_beam` to read.

    Staging creates a model's output directory before its inference job writes into it, so the directory
    existing is not evidence that the model has run: a mid-flight model must be skipped, not loaded.
    """
    return bool(glob.glob(os.path.join(pred_dir, "*_predictions.csv")))


def load_top_beam(pred_dir: str) -> pd.DataFrame:
    """Top-beam prediction per spectrum for one model.

    Returns
    -------
    pd.DataFrame
        ``rawbase``, ``scan``, I/L-merged ``pep_pred`` and the model's own confidence ``score`` (scales are
        not comparable across models; calibrate before comparing).
    """
    preds = ev.load_predictions(pred_dir)
    pep_col = next(c for c in preds.columns if "detokenized_unmodified" in c)
    preds = preds.rename(columns={"spec_idx": "scan"})
    preds["pep_pred"] = preds[pep_col].map(ev.il)
    preds["score"] = pd.to_numeric(preds["score"], errors="coerce")
    if "beam_rank" in preds:
        preds = preds[preds["beam_rank"] == 0]
    return preds.drop_duplicates(["rawbase", "scan"])[["rawbase", "scan", "pep_pred", "score"]]


def scored_spectra(preds: pd.DataFrame, lab: pd.DataFrame) -> pd.DataFrame:
    """Labelled spectra left-joined to one model's predictions, with an ``exact`` flag.

    Parameters
    ----------
    preds : pd.DataFrame
        Output of :func:`load_top_beam`.
    lab : pd.DataFrame
        Output of :func:`load_labels`.

    Returns
    -------
    pd.DataFrame
        ``lab`` restricted to raw files the model processed, plus ``pep_pred`` (empty string where the model
        skipped the spectrum) and boolean ``exact``.
    """
    scoped = lab[lab["rawbase"].isin(set(preds["rawbase"]))]
    m = scoped.merge(preds, on=["rawbase", "scan"], how="left")
    m["pep_pred"] = m["pep_pred"].fillna("")
    m["exact"] = m["pep_pred"] == m["pep_gt"]
    return m


def novel_on_unidentified(
    preds: pd.DataFrame, lab: pd.DataFrame, length_range: tuple[int, int] | None = None
) -> pd.DataFrame:
    """Predictions that go beyond the search engine: unidentified scan, peptide the search never reported.

    Three filters, all necessary. The scan must carry no ground-truth PSM, because a peptide missing from the
    ground truth on an *identified* spectrum is a sequencing error rather than a discovery. The peptide must
    be absent from the whole ground-truth peptide set, so re-detecting a known peptide on another scan does
    not count as new. And it must be a real sequence: decoder tokens leak into the peptide string on exactly
    these noisy spectra (11.7% of AlphaNovo's predictions here), and a ``<UNK>`` is not a discovery.

    Restricted to raw files the search actually processed: a run nobody searched cannot support a claim
    about what the search missed.

    Parameters
    ----------
    preds : pd.DataFrame
        Output of :func:`load_top_beam`, covering every spectrum the model was run on.
    lab : pd.DataFrame
        Output of :func:`load_labels`.
    length_range : tuple[int, int] | None
        Inclusive peptide-length window, e.g. ``(8, 11)`` for class I. Pass it whenever the yield is compared
        against a binding predictor: the predictors only score the ligand window, so an unrestricted count
        would be measured over a wider population than its validated subset.

    Returns
    -------
    pd.DataFrame
        ``rawbase``, ``scan``, ``pep_pred``, ``score`` and the ``sample`` the raw file belongs to (needed to
        know which genotype a peptide should be scored against). Empty when the model only ever saw labelled
        spectra, which is the case for every model run on ``mgf_labeled/``.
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


def per_length(spectra: pd.DataFrame, lengths: list[int]) -> pd.DataFrame:
    """Recall and precision per exact peptide length for one model.

    Recall is ``exact / labelled`` (a skipped spectrum counts as a miss); precision is
    ``exact / predicted``. Both are keyed on the ground-truth length, so the two share a population and
    separate only where a model declines to predict.

    Parameters
    ----------
    spectra : pd.DataFrame
        Output of :func:`scored_spectra`.
    lengths : list[int]
        Exact peptide lengths to report, in plot order.

    Returns
    -------
    pd.DataFrame
        One row per length with ``nAA``, ``n_labeled``, ``n_predicted``, ``recall``, ``precision``.
    """
    rows = []
    for length in lengths:
        d = spectra[spectra["nAA"] == length]
        made = d[d["pep_pred"] != ""]
        rows.append(
            {
                "nAA": length,
                "n_labeled": len(d),
                "n_predicted": len(made),
                "recall": d["exact"].mean() if len(d) else float("nan"),
                "precision": made["exact"].mean() if len(made) else float("nan"),
            }
        )
    return pd.DataFrame(rows)
