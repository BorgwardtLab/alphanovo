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

from alphapeptseq.model.metrics import PeptideRecovery


def get_metrics(
    decoder_vocab_size: int, padding_idx: int, prefix: str
) -> Dict[str, torchmetrics.Metric]:
    return {
        f"{prefix}_f1": MulticlassF1Score(
            num_classes=decoder_vocab_size, ignore_index=padding_idx
        ),
        f"{prefix}_matthews": MulticlassMatthewsCorrCoef(
            num_classes=decoder_vocab_size, ignore_index=padding_idx
        ),
        f"{prefix}_precision": MulticlassPrecision(
            num_classes=decoder_vocab_size, ignore_index=padding_idx
        ),
        f"{prefix}_recall": MulticlassRecall(
            num_classes=decoder_vocab_size, ignore_index=padding_idx
        ),
        f"{prefix}_pep_acc": PeptideRecovery(),
        f"{prefix}_acc": MulticlassAccuracy(
            num_classes=decoder_vocab_size, ignore_index=padding_idx
        ),
    }
