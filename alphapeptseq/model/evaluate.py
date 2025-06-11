"""Methods to evaluate peptide-spectrum predictions."""

from typing import Dict

import torchmetrics
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphapeptseq.tokenizers import Alphabet
from alphapeptseq.utils.metrics import (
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
)


def get_batchable_metrics(
    prefix: str, alphabet: Alphabet, max_len: int = 100
) -> Dict[str, torchmetrics.Metric]:
    """Get a dictionary of metrics for evaluating peptide sequence predictions.

    Parameters
    ----------
    prefix : str
        Prefix to add to metric names to distinguish between training/validation/test.
    alphabet : Alphabet
        The alphabet object containing the mapping between tokens and indices.

    Returns
    -------
    Dict[str, torchmetrics.Metric]
        Dictionary mapping metric names to metric objects. Includes all metrics
        that are batchable.
    """
    return {
        f"{prefix}/f1": AminoAcidMetric(
            metric_class=MulticlassF1Score,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/precision": AminoAcidMetric(
            metric_class=MulticlassPrecision,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/recall": AminoAcidMetric(
            metric_class=MulticlassRecall,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/acc": AminoAcidMetric(
            metric_class=MulticlassAccuracy,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}/pep_acc": PeptideRecovery(alphabet=alphabet),
        f"{prefix}/editdist": PeptideLevenshtein(alphabet=alphabet),
        f"{prefix}/jaccard": PeptideJaccard(alphabet=alphabet),
        f"{prefix}/jaccardcount": PeptideJaccardCount(alphabet=alphabet),
        f"{prefix}/mass_er": MassER(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_matches_precursor": MassMatchesPrecursor(
            alphabet=alphabet, max_len=max_len
        ),
        f"{prefix}/mass_precision_recall_batched": MassPrecisionRecallBatched(
            alphabet=alphabet, max_len=max_len
        ),
    }


def get_unbatchable_metrics(
    prefix: str, alphabet: Alphabet, max_len: int = 100
) -> Dict[str, torchmetrics.Metric]:
    """Get a dictionary of metrics for evaluating peptide sequence predictions.

    Parameters
    ----------
    prefix : str
        Prefix to add to metric names to distinguish between training/validation/test.
    alphabet : Alphabet
        The alphabet object containing the mapping between tokens and indices.

    Returns
    -------
    Dict[str, torchmetrics.Metric]
        Dictionary mapping metric names to metric objects. Includes all metrics
        that are not batchable.
    """
    return {
        f"{prefix}/mass_auc": MassAUC(alphabet=alphabet, max_len=max_len),
        f"{prefix}/mass_precision_recall": MassPrecisionRecall(
            alphabet=alphabet, max_len=max_len
        ),
        f"{prefix}/mass_recall_at_fdr": MassRecallAtFDR(
            alphabet=alphabet, max_len=max_len
        ),
    }
