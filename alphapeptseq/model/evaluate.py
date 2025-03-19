"""Methods to evaluate peptide-spectrum predictions."""

from typing import Dict

import torchmetrics
from torchmetrics.classification import (
    MulticlassAccuracy,
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphapeptseq.model.metrics import (
    AminoAcidMetric,
    PeptideJaccard,
    PeptideJaccardCount,
    PeptideLevenshtein,
    PeptideRecovery,
)
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet


def get_metrics(
    prefix: str, alphabet: Alphabet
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
        Dictionary mapping metric names to metric objects. Includes:
        - F1 score
        - Matthews correlation coefficient
        - Precision
        - Recall
        - Peptide recovery (exact sequence matches)
        - Token accuracy
        - Levenshtein edit distance
        - Jaccard similarity (unique tokens)
        - Jaccard count similarity (token frequencies)
    """
    return {
        f"{prefix}_f1": AminoAcidMetric(
            metric_class=MulticlassF1Score,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}_matthews": AminoAcidMetric(
            metric_class=MulticlassMatthewsCorrCoef,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
        ),
        f"{prefix}_precision": AminoAcidMetric(
            metric_class=MulticlassPrecision,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}_recall": AminoAcidMetric(
            metric_class=MulticlassRecall,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}_acc": AminoAcidMetric(
            metric_class=MulticlassAccuracy,
            alphabet=alphabet,
            num_classes=len(alphabet.tokens),
            ignore_index=alphabet.padding_idx,
            average="micro",
        ),
        f"{prefix}_pep_acc": PeptideRecovery(alphabet=alphabet),
        f"{prefix}_editdist": PeptideLevenshtein(alphabet=alphabet),
        f"{prefix}_jaccard": PeptideJaccard(alphabet=alphabet),
        f"{prefix}_jaccardcount": PeptideJaccardCount(alphabet=alphabet),
    }
