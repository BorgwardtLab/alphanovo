"""Methods to evaluate peptide-spectrum predictions."""

import torchmetrics

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.metrics import (
    AminoAcidMetric,
    MassAUC,
    MassER,
    MassMatchesPrecursor,
    MassPrecisionRecall,
    MassPrecisionRecallBatched,
    MassRecallAtFDR,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
    PrecursorMatchRate,
)


def get_batchable_metrics(  # noqa: PLR0913
    prefix: str,
    alphabet: Alphabet,
    max_len: int = 100,
    *,
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
    precursor_match_mode: str,
) -> dict[str, torchmetrics.Metric]:
    """Get a dictionary of metrics for evaluating peptide sequence predictions.

    Parameters
    ----------
    prefix : str
        Prefix to add to metric names to distinguish between training/validation/test.
    alphabet : Alphabet
        The alphabet object containing the mapping between tokens and indices.
    max_len : int, optional
        Maximum peptide sequence length supported by mass-based metrics.
    precursor_mass_tol : float
        Ppm tolerance for ppm-mode precursor matching.
    isotope_error_range : tuple[int, int]
        Inclusive isotope-error range used by the match-rate metric.
    precursor_match_mode : str
        Precursor matching mode. The ``match_rate_window`` metric is only emitted in
        ``'window'`` mode, since it requires a per-spectrum isolation window for every
        spectrum and would otherwise raise ``IsolationWindowMissing``.

    Returns
    -------
    Dict[str, torchmetrics.Metric]
        Dictionary mapping metric names to metric objects. Includes all metrics
        that are batchable.
    """
    metrics: dict[str, torchmetrics.Metric] = {
        # Micro-averaged amino acid F1, precision, recall and accuracy coincide.
        f"{prefix}/f1": AminoAcidMetric(alphabet),
        f"{prefix}/precision": AminoAcidMetric(alphabet),
        f"{prefix}/recall": AminoAcidMetric(alphabet),
        f"{prefix}/acc": AminoAcidMetric(alphabet),
        f"{prefix}/pep_acc": PeptideRecovery(alphabet=alphabet),
        f"{prefix}/editdist": PeptideLevenshtein(alphabet=alphabet),
        f"{prefix}/jaccard": PeptideJaccard(alphabet=alphabet),
        f"{prefix}/jaccardcount": PeptideJaccardCount(alphabet=alphabet),
        f"{prefix}/mass_er": MassER(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_matches_precursor": MassMatchesPrecursor(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_precision_recall_batched": MassPrecisionRecallBatched(alphabet=alphabet, max_len=max_len),
    }
    # Window match-rate requires a complete per-spectrum isolation window for every spectrum;
    # only emit it in window mode so ppm-mode validation/eval never requires windows.
    if precursor_match_mode == "window":
        metrics[f"{prefix}/match_rate_window"] = PrecursorMatchRate(
            alphabet,
            match_mode="window",
            precursor_mass_tol=precursor_mass_tol,
            isotope_error_range=isotope_error_range,
            max_len=max_len,
        )
    return metrics


def get_unbatchable_metrics(
    prefix: str,
    alphabet: Alphabet,
    max_len: int = 100,
) -> dict[str, torchmetrics.Metric]:
    """Get a dictionary of metrics for evaluating peptide sequence predictions.

    Parameters
    ----------
    prefix : str
        Prefix to add to metric names to distinguish between training/validation/test.
    alphabet : Alphabet
        The alphabet object containing the mapping between tokens and indices.
    max_len : int, optional
        Maximum peptide sequence length supported by mass-based metrics.

    Returns
    -------
    Dict[str, torchmetrics.Metric]
        Dictionary mapping metric names to metric objects. Includes all metrics
        that are not batchable.
    """
    metrics: dict[str, torchmetrics.Metric] = {
        f"{prefix}/mass_auc": MassAUC(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_precision_recall": MassPrecisionRecall(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_recall_at_fdr": MassRecallAtFDR(alphabet=alphabet, max_len=max_len),
    }
    return metrics
