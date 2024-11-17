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
        f"{prefix}_pep_acc": PeptideRecovery(),
        f"{prefix}_acc": MulticlassAccuracy(
            num_classes=len(alphabet.tokens), ignore_index=alphabet.padding_idx
        ),
        f"{prefix}_editdist": PeptideLevenshtein(alphabet=alphabet),
        f"{prefix}_jaccard": PeptideJaccard(alphabet=alphabet),
        f"{prefix}_jaccardcount": PeptideJaccardCount(alphabet=alphabet),
    }
