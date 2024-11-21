"""Methods to evaluate peptide-spectrum predictions."""

from typing import Dict

import torchmetrics
from torchmetrics.classification import (
    MulticlassF1Score,
    MulticlassMatthewsCorrCoef,
    MulticlassAccuracy,
    MulticlassPrecision,
    MulticlassRecall,
)

from alphapeptseq.model.metrics import (
    PeptideRecovery,
    PeptideLevenshtein,
    PeptideJaccard,
    PeptideJaccardCount,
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
        f"{prefix}_f1": MulticlassF1Score(
            num_classes=len(alphabet.tokens), ignore_index=alphabet.padding_idx
        ),
        f"{prefix}_matthews": MulticlassMatthewsCorrCoef(
            num_classes=len(alphabet.tokens), ignore_index=alphabet.padding_idx
        ),
        f"{prefix}_precision": MulticlassPrecision(
            num_classes=len(alphabet.tokens), ignore_index=alphabet.padding_idx
        ),
        f"{prefix}_recall": MulticlassRecall(
            num_classes=len(alphabet.tokens), ignore_index=alphabet.padding_idx
        ),
        f"{prefix}_pep_acc": PeptideRecovery(alphabet=alphabet),
        f"{prefix}_acc": MulticlassAccuracy(
            num_classes=len(alphabet.tokens), ignore_index=alphabet.padding_idx
        ),
        f"{prefix}_editdist": PeptideLevenshtein(alphabet=alphabet),
        f"{prefix}_jaccard": PeptideJaccard(alphabet=alphabet),
        f"{prefix}_jaccardcount": PeptideJaccardCount(alphabet=alphabet),
    }
