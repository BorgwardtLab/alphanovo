"""Metrics for evaluating peptide sequence predictions.

This module provides a comprehensive set of metrics for assessing the quality
of de novo peptide sequencing predictions. Metrics are organized into two
main categories:

1. **Sequence-based metrics**: Compare predicted and target sequences directly
   - PeptideRecovery: Exact sequence match rate
   - PeptideLevenshtein: Edit distance between sequences
   - PeptideJaccard: Set-based amino acid overlap
   - PeptideJaccardCount: Count-based amino acid overlap
   - AminoAcidMetric: Wrapper for torchmetrics classification metrics

2. **Mass-based metrics**: Account for mass spectrometry measurement principles
   - MassER: Mass-equivalent amino acid error rate
   - MassAUC: Area under precision-recall curve
   - MassPrecisionRecall: Precision/recall using mass-based matching
   - MassRecallAtFDR: Recall at specified false discovery rate
   - MassMatchesPrecursor: Precursor mass matching accuracy

Mass-based metrics use the NOVOR matching algorithm (cumulative mass alignment)
and are more appropriate for mass spectrometry applications where amino acids
with identical masses are indistinguishable (e.g., I/L, K/Q).

All metrics inherit from AbstractPeptideMetric and follow the torchmetrics API:
    metric = MetricClass(alphabet=alphabet)
    metric.update(preds, targets)
    result = metric.compute()
    metric.reset()

Some metrics (MassAUC, MassPrecisionRecall, MassRecallAtFDR) cannot be computed
in batches; call compute_unbatched() with the full dataset instead of update()/compute().
"""

import inspect
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, NamedTuple, cast, override

import jiwer
import numpy as np
import torch
import torchmetrics
from alphabase.constants.atom import MASS_ISOTOPE
from torchmetrics.classification import MulticlassAccuracy, MulticlassF1Score, MulticlassPrecision, MulticlassRecall
from torchmetrics.functional.text import edit_distance

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.window_scoring import (
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_tensor,
)

# Set of metrics that cannot be processed in batches via the .update() method.
UNBATCHABLE_METRICS = ["MassAUC", "MassPrecisionRecall", "MassRecallAtFDR"]


class AbstractPeptideMetric(torchmetrics.Metric, ABC):
    """Base class for peptide metrics (can be peptide-level or AA-level metrics)."""

    def __init__(
        self,
        alphabet: Alphabet,
        max_len: int = 100,
    ) -> None:
        super().__init__()
        self.alphabet = alphabet
        self.max_len = max_len

    @property
    @abstractmethod
    def conf_required(self) -> bool: ...

    @property
    @abstractmethod
    def prec_mz_required(self) -> bool: ...

    @property
    @abstractmethod
    def prec_charge_required(self) -> bool: ...

    @property
    @abstractmethod
    def is_batchable(self) -> bool: ...

    @property
    def isolation_windows_required(self) -> bool:
        """Whether ``update`` should receive per-spectrum isolation windows."""
        return False

    @abstractmethod
    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        pass

    @abstractmethod
    def compute(self) -> Any:  # TODO: (types) clarify type
        pass

    @abstractmethod
    def reset(self) -> None:
        super().reset()

    def pad_and_stack_sequences(
        self, preds: torch.Tensor | list[torch.Tensor], targets: torch.Tensor | list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad sequences to max_len, supporting both single tensors and lists of tensors.

        Note: if a list of tensors is provided, they are stacked into a single tensor.
        """

        def _prepare(tensor_like: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
            if isinstance(tensor_like, list):
                flattened: list[torch.Tensor] = []
                for item in tensor_like:
                    if item.dim() == 1:
                        flattened.append(item)
                    else:
                        flattened.extend(list(item.unbind(dim=0)))
                return cast("torch.Tensor", self.alphabet.pad_to_length(flattened, self.max_len))
            tensor = tensor_like
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            return cast("torch.Tensor", self.alphabet.pad_to_length(tensor, self.max_len))

        preds_is_list = isinstance(preds, list)
        targets_is_list = isinstance(targets, list)
        if preds_is_list != targets_is_list:
            raise ValueError("Both preds and targets must be either tensors or lists, not a mix")

        padded_preds = _prepare(preds)
        padded_targets = _prepare(targets)
        return padded_preds, padded_targets


class PeptideRecovery(AbstractPeptideMetric):
    """Metric for calculating the recovery of peptide sequences.

    This class compares predicted and target sequences to determine
    the proportion of exact matches across a specified dimension.

    Notes
    -----
    For distributed training, this metric uses 'sum' reduction which
    aggregates counts across all GPUs. The final metric is computed as
    total_matches / total_count across all processes.
    """

    def __init__(
        self,
        alphabet: Alphabet,
        dim: int = 1,
    ) -> None:
        super().__init__(alphabet=alphabet)
        self.dim = dim
        self.add_state("matches", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        pred_strings, target_strings = (
            self.alphabet.decode(preds, to_single_char=True, remove_special_tokens=True),
            self.alphabet.decode(targets, to_single_char=True, remove_special_tokens=True),
        )
        # Compare strings and create tensor directly with proper dtype and device
        sequence_match = torch.tensor(
            [pred_str == target_str for pred_str, target_str in zip(pred_strings, target_strings, strict=False)],
            dtype=torch.bool,
            device=preds.device,
        )
        self.matches += sequence_match.sum()
        self.count += preds.shape[0]

    def compute(self) -> torch.Tensor:
        """
        Compute the final performance metric.

        Returns
        -------
            torch.Tensor: The final performance metric.
        """
        return self.matches.float() / self.count.float()

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        self.matches = torch.tensor(0, device=self.matches.device)
        self.count = torch.tensor(0, device=self.count.device)


class PeptideLevenshtein(AbstractPeptideMetric):
    """Compute the Levenshtein distance between predicted and target peptide sequences.

    Notes
    -----
    The Levenshtein distance is calculated by converting the predicted and target
    token indices back to single character strings (instead of multi char abbreviation
    of the PTM), using a mapping that ensures unique characters for each token.

    The distance is computed between each predicted and target sequence pair in
    the batch, measuring the minimum number of single-character edits (insertions,
    deletions, or substitutions) required to change one sequence into the other.

    For distributed training, distances are summed across all GPUs and normalized
    by the total count to produce consistent metrics regardless of the number of
    devices used.
    """

    distances: torch.Tensor
    total: torch.Tensor

    def __init__(
        self,
        substitution_cost: int = 1,
        alphabet: Alphabet | None = None,
    ) -> None:
        """Initialize the Levenshtein distance metric.

        Parameters
        ----------
        substitution_cost : int, optional
            The cost of substituting one character for another in the Levenshtein
            distance calculation. Default is 1.0.
        alphabet : Alphabet, optional
            The Alphabet object containing the mapping between tokens and indices.
            This is used to convert the predicted and target indices back to characters
            for string comparison.
        """
        super().__init__(alphabet=alphabet)
        if not isinstance(substitution_cost, int) or substitution_cost < 0:
            raise ValueError(f"substitution_cost must be a nonnegative integer, got {substitution_cost}")
        self.substitution_cost = substitution_cost
        self.add_state("distances", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0), dist_reduce_fx="sum")

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """
        Update the state with the predicted and target sequences.

        Args
        ----
            preds (torch.Tensor): The predicted sequences.
            targets (torch.Tensor): The target sequences.

        Returns
        -------
            None
        """
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        pred_strings, target_strings = (
            self.alphabet.decode(preds, to_single_char=True, remove_special_tokens=True),
            self.alphabet.decode(targets, to_single_char=True, remove_special_tokens=True),
        )

        unequal_pairs = [
            (pred, target) for pred, target in zip(pred_strings, target_strings, strict=True) if pred != target
        ]
        if unequal_pairs:
            predictions, references = zip(*unequal_pairs, strict=True)
            distance = edit_distance(predictions, references, substitution_cost=self.substitution_cost, reduction="sum")
            self.distances += distance.to(preds.device)
        self.total += len(pred_strings)

    def compute(self) -> torch.Tensor:
        """Compute the final performance metric."""
        return self.distances / self.total

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()


class PeptideJaccard(AbstractPeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences.

    Notes
    -----
    Often it's easier to predict the type of AAs predicted but harder to predict
    the order of the (modified) AAs.

    For distributed training, Jaccard scores are summed across all GPUs and
    divided by the total count to ensure consistent metrics across devices.

    TODO: normalize by the cardiality of the set for each peptide?
    """

    def __init__(
        self,
        alphabet: Alphabet | None = None,
        eps: float = 1e-10,
    ) -> None:
        super().__init__(alphabet=alphabet)
        self.add_state("jaccard", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.eps = eps

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """Update the state with the predicted and target sequences.

        TODO:
        - Maybe circumvent the need to convert to strings by using the tokens
            directly?
        """
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        pred_strings, target_strings = (
            self.alphabet.decode(preds, to_single_char=True, remove_special_tokens=True),
            self.alphabet.decode(targets, to_single_char=True, remove_special_tokens=True),
        )
        for pred_string, target_string in zip(pred_strings, target_strings, strict=False):
            unique_target_chars = set(target_string)
            unique_pred_chars = set(pred_string)
            self.jaccard += len(unique_pred_chars & unique_target_chars) / (
                len(unique_target_chars)
                + len(unique_pred_chars)
                - len(unique_pred_chars & unique_target_chars)
                + self.eps
            )
            self.total += 1

    def compute(self) -> torch.Tensor:
        """Compute the final performance metric."""
        return self.jaccard / self.total if self.total > 0 else torch.tensor(0.0, device=self.jaccard.device)

    def reset(self) -> None:
        """Reset the state of the metric."""
        self.jaccard = torch.tensor(0.0, device=self.jaccard.device)
        self.total = torch.tensor(0.0, device=self.total.device)


class PeptideJaccardCount(AbstractPeptideMetric):
    """Compute count-based Jaccard similarity between predicted and target sequences.

    This metric computes the intersection of amino acid counts divided by the
    total count in the target sequence:

        score = sum(min(count_pred[aa], count_target[aa]) for aa in AAs) / sum(count_target[aa])

    This is similar to recall but accounts for amino acid multiplicity. Unlike
    standard Jaccard similarity (which treats sequences as sets), this metric
    considers the number of times each amino acid appears.

    Example:
        target: "PEPTIDE"  -> P:2, E:2, T:1, I:1, D:1
        pred:   "PEPPTIDE" -> P:3, E:2, T:1, I:1, D:1
        score = (min(3,2) + min(2,2) + min(1,1) + min(1,1) + min(1,1)) / (2+2+1+1+1)
              = (2 + 2 + 1 + 1 + 1) / 7 = 7/7 = 1.0

    Note: The current implementation normalizes by target counts (similar to recall).
    Alternative normalizations (e.g., union of counts) are not currently implemented.

    For distributed training, match counts are summed across all GPUs to produce
    consistent results regardless of the number of devices.

    Args:
        alphabet: The alphabet containing token mappings
    """

    def __init__(self, alphabet: Alphabet | None = None) -> None:
        super().__init__(alphabet=alphabet)
        self.add_state(
            "value_count_matches",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total_target_counts",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    def update(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """Update the state with the predicted and target sequences."""
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        pred_strings, target_strings = (
            self.alphabet.decode(preds, to_single_char=True, remove_special_tokens=True),
            self.alphabet.decode(targets, to_single_char=True, remove_special_tokens=True),
        )
        for pred_string, target_string in zip(pred_strings, target_strings, strict=False):
            pred_counts = Counter(pred_string)
            target_counts = Counter(target_string)
            self.value_count_matches += sum(list((pred_counts & target_counts).values()))
            self.total_target_counts += sum(list(target_counts.values()))

    def compute(self) -> torch.Tensor:
        """Compute the final performance metric."""
        return (
            self.value_count_matches / self.total_target_counts
            if self.total_target_counts > 0
            else torch.tensor(0.0, device=self.value_count_matches.device)
        )

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        self.value_count_matches = torch.tensor(0.0, device=self.value_count_matches.device)
        self.total_target_counts = torch.tensor(0.0, device=self.total_target_counts.device)


class AminoAcidMetric(AbstractPeptideMetric):
    """Wrapper class for amino acid level torchmetrics that removes special tokens before computing metrics.

    Notes
    -----
    For distributed training, this metric uses 'sum' reduction to aggregate
    the sum and count of metric values from all GPUs. The final metric is
    computed as total_sum / total_count, ensuring consistent results regardless
    of how samples are distributed across devices.
    """

    def __init__(
        self,
        metric_class: type[torchmetrics.Metric],
        alphabet: Alphabet,
        **metric_kwargs,
    ) -> None:
        """Initialize the wrapper metric.

        Parameters
        ----------
        metric_class : type[torchmetrics.Metric]
            The torchmetrics class to wrap.
        alphabet : Alphabet
            The peptide alphabet.
        **metric_kwargs : Any
            Additional arguments passed to the metric class.
        """
        super().__init__(alphabet=alphabet)
        self.metric_class = metric_class
        self.metric_kwargs = dict(metric_kwargs)
        self._micro_accuracy = metric_class in {
            MulticlassAccuracy,
            MulticlassF1Score,
            MulticlassPrecision,
            MulticlassRecall,
        } and metric_kwargs == {
            "num_classes": len(alphabet.tokens),
            "ignore_index": alphabet.padding_idx,
            "average": "micro",
        }
        self.samplewise_metric_kwargs = {**metric_kwargs, "multidim_average": "samplewise"}
        if not self._micro_accuracy:
            self.metric = metric_class(**metric_kwargs)
            self.samplewise_metric = self._build_samplewise_metric(metric_class, self.samplewise_metric_kwargs)
        self.add_state("metric_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("metric_count", default=torch.tensor(0), dist_reduce_fx="sum")

    def _build_samplewise_metric(
        self, metric_class: type[torchmetrics.Metric], samplewise_kwargs: dict[str, Any]
    ) -> torchmetrics.Metric | None:
        """Build a samplewise variant of the wrapped metric when supported.

        Parameters
        ----------
        metric_class : type[torchmetrics.Metric]
            The torchmetrics class to wrap.
        samplewise_kwargs : dict[str, Any]
            Keyword arguments including multidim_average='samplewise'.

        Returns
        -------
        torchmetrics.Metric | None
            The samplewise metric instance, or None if not supported.
        """
        sig = inspect.signature(metric_class)
        if "multidim_average" not in sig.parameters:
            warnings.warn(
                f"{metric_class.__name__} does not support multidim_average parameter. "
                "Falling back to per-sequence AminoAcidMetric updates.",
                UserWarning,
                stacklevel=2,
            )
            return None

        return metric_class(**samplewise_kwargs)

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    def _compute_sequence_metric(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Compute metric for a single sequence pair after masking padding tokens.

        Parameters
        ----------
        pred : torch.Tensor
            Predicted sequence tensor.
        tgt : torch.Tensor
            Target sequence tensor.

        Returns
        -------
        torch.Tensor
            Computed metric value.

        Raises
        ------
        ValueError
            If either sequence is empty.

        Notes
        -----
        Keeps tensors on their original device for proper distributed training
        support. TorchMetrics handles device management internally.
        """
        if pred.numel() == 0 or tgt.numel() == 0:
            raise ValueError("Empty sequences")

        metric = self.metric_class(**self.metric_kwargs).to(pred.device)
        return metric(pred, tgt)

    def _compact_tokens(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Left-align the tokens preceding EOS, preserving their relative positions."""
        trimmed, _ = self.alphabet.trim_after_eos(tokens)
        keep = (
            (trimmed != self.alphabet.padding_idx)
            & (trimmed != self.alphabet.cls_idx)
            & (trimmed != self.alphabet.eos_idx)
        )
        order = (~keep).int().argsort(dim=1, stable=True)
        return trimmed.masked_fill(~keep, self.alphabet.padding_idx).gather(1, order), keep.sum(dim=1)

    def _update_micro_accuracy(self, preds: torch.Tensor, targets: torch.Tensor) -> None:
        """All four micro averages count correct labels over non-padding target positions."""
        preds, pred_lengths = self._compact_tokens(preds)
        targets, target_lengths = self._compact_tokens(targets)
        include = (pred_lengths != 0) & (target_lengths != 0)
        preds, targets = preds[include], targets[include]
        classes = self.metric_kwargs["num_classes"]
        if ((targets < 0) | (targets >= classes) | (preds < 0) | (preds >= classes)).any():
            raise RuntimeError(f"Expected amino acid class indices in [0, {classes})")
        correct = ((preds == targets) & (targets != self.alphabet.padding_idx)).sum(dim=1)
        score_dtype = torch.get_default_dtype() if self.metric_class is MulticlassF1Score else torch.float32
        self.metric_sum += (correct.to(score_dtype) / target_lengths[include].to(score_dtype)).sum()
        self.metric_count += include.sum()

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """Update state after removing special tokens.

        Parameters
        ----------
        preds : torch.Tensor | list[torch.Tensor]
            Predicted sequence tensor or list of tensors.
        targets : torch.Tensor | list[torch.Tensor]
            Target sequence tensor or list of tensors.
        prec_mz : torch.Tensor | None, optional
            Precursor m/z values (not used by this metric).
        prec_charge : torch.Tensor | None, optional
            Precursor charge values (not used by this metric).
        conf : torch.Tensor | None, optional
            Confidence scores (not used by this metric).

        Raises
        ------
        ValueError
            If input tensors are empty or invalid.
        """
        preds, targets = self.pad_and_stack_sequences(preds, targets)

        if preds.numel() == 0 or targets.numel() == 0:
            raise ValueError("Input tensors cannot be empty")

        if self._micro_accuracy and preds.shape == targets.shape and preds.dtype == targets.dtype == torch.long:
            self._update_micro_accuracy(preds, targets)
            return

        clean_preds = self.alphabet.remove_special_tokens(preds)
        clean_target = self.alphabet.remove_special_tokens(targets)

        # Skip sequence pairs that become empty after removing special tokens.
        non_empty_preds: list[torch.Tensor] = []
        non_empty_targets: list[torch.Tensor] = []
        for pred, tgt in zip(clean_preds, clean_target, strict=False):
            if pred.numel() == 0 or tgt.numel() == 0:
                continue
            non_empty_preds.append(pred)
            non_empty_targets.append(tgt)

        if len(non_empty_preds) == 0:
            return

        batch_max_len = max(
            max(pred.shape[0], tgt.shape[0]) for pred, tgt in zip(non_empty_preds, non_empty_targets, strict=False)
        )
        pred_padded = self.alphabet.pad_to_length(non_empty_preds, batch_max_len)
        tgt_padded = self.alphabet.pad_to_length(non_empty_targets, batch_max_len)

        if self._micro_accuracy or self.samplewise_metric is not None:
            samplewise_metric = self.metric_class(**self.samplewise_metric_kwargs).to(pred_padded.device)
            metric_values = samplewise_metric(pred_padded, tgt_padded)
            if metric_values.dim() == 0:
                metric_values = metric_values.unsqueeze(0)
        else:
            metric_values = torch.stack(
                [self._compute_sequence_metric(pred, tgt) for pred, tgt in zip(pred_padded, tgt_padded, strict=False)]
            )

        if metric_values.dim() != 1:
            raise ValueError(
                "AminoAcidMetric expects scalar per-sequence metric values. "
                f"Received tensor with shape {tuple(metric_values.shape)}."
            )

        finite_mask = torch.isfinite(metric_values)
        if finite_mask.any():
            self.metric_sum += metric_values[finite_mask].sum()
            self.metric_count += finite_mask.sum()

    def compute(self) -> torch.Tensor:
        """Compute the wrapped metric."""
        if self.metric_count == 0:
            # Return 0.0 for empty metrics (e.g., all sequences were empty)
            return torch.tensor(0.0, device=self.metric_sum.device)
        return self.metric_sum / self.metric_count.float()

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        self.metric_sum = torch.tensor(0.0, device=self.metric_sum.device)
        self.metric_count = torch.tensor(0, device=self.metric_count.device)


class MassAlignment(NamedTuple):
    """Per-spectrum NOVOR counts for one set of peptide pairs and mass tolerances."""

    target_lengths: np.ndarray
    pred_lengths: np.ndarray
    matched_residues: np.ndarray

    @property
    def peptide_matches(self) -> np.ndarray:
        """Whether a nonempty prediction matches every residue of its target."""
        return (
            (self.pred_lengths > 0)
            & (self.pred_lengths == self.target_lengths)
            & (self.matched_residues == self.target_lengths)
        )

    def counts(
        self, conf: torch.Tensor | np.ndarray | list[float] | None, threshold: float | None
    ) -> tuple[int, int, int, int, int]:
        """Count target residues, accepted residues, residue matches, accepted peptides and peptide matches."""
        accepted = self.pred_lengths > 0
        if conf is not None and threshold is not None:
            scores = conf.cpu().numpy() if isinstance(conf, torch.Tensor) else np.asarray(conf)
            if len(scores) < len(accepted):
                raise IndexError(f"Only {len(scores)} confidence scores for {len(accepted)} peptide pairs")
            accepted &= scores[: len(accepted)] >= threshold
        return (
            int(self.target_lengths.sum()),
            int(self.pred_lengths[accepted].sum()),
            int(self.matched_residues[accepted].sum()),
            int(accepted.sum()),
            int((self.peptide_matches & accepted).sum()),
        )


class MassMetrics(AbstractPeptideMetric):
    """Peptide metrics class. Adapted from InstaNovo.

    Parameters
    ----------
    alphabet : Alphabet
        The alphabet containing token-to-mass mappings
    isotope_error_range : list[int], default=[0, 1]
        Range of isotope errors to consider when matching precursor masses.
        [0, 1] means to check both C12 (no isotope shift) and C13 (one isotope shift).
        Each isotope adds approximately MASS_ISOTOPE Da to the precursor mass.
        This accounts for incorrect isotope peak selection during precursor detection.
    cum_mass_threshold : float, default=0.5
        Threshold in Daltons for cumulative mass matching in the NOVOR algorithm.
    ind_mass_threshold : float, default=0.1
        Threshold in Daltons for individual amino acid mass matching.
    max_len : int, default=100
        Maximum sequence length for padding.
    """

    def __init__(
        self,
        alphabet: Alphabet,
        isotope_error_range: list[int] = [0, 1],
        cum_mass_threshold: float = 0.5,
        ind_mass_threshold: float = 0.1,
        max_len: int = 100,
    ) -> None:
        super().__init__(alphabet=alphabet)
        self.max_len = max_len
        self.isotope_error_range = isotope_error_range
        self.cum_mass_threshold = cum_mass_threshold
        self.ind_mass_threshold = ind_mass_threshold

    @property
    def is_batchable(self) -> bool:
        return True

    @abstractmethod
    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """Update metric state with batch of predictions."""

    @abstractmethod
    def reset(self) -> None:
        """Reset metric state."""

    def _validate_precursor_inputs(
        self,
        prec_mz: torch.Tensor | list[torch.Tensor] | None,
        prec_charge: torch.Tensor | list[torch.Tensor] | None,
        isolation_windows: torch.Tensor | None = None,
    ) -> None:
        """Validate precursor inputs supplied to ``update``.

        Centralizes the precursor-input contract for all precursor-consuming metrics so it
        holds for every caller, including paths that bypass the dataset collator (external
        model evaluation, direct ``update`` calls in tests). Checks are keyed on the metric's
        ``*_required`` flags. These values are the divisors in the mass/ppm computations, so a
        non-positive or non-finite value would silently produce garbage rather than fail.

        Parameters
        ----------
        prec_mz : torch.Tensor | list[torch.Tensor] | None
            Precursor m/z values.
        prec_charge : torch.Tensor | list[torch.Tensor] | None
            Precursor charges.
        isolation_windows : torch.Tensor | None, optional
            Per-spectrum windows ``[target_mz, lower_offset, upper_offset]``; validated only
            when the metric requires them.

        Raises
        ------
        ValueError
            If a required precursor input is missing, non-finite, or non-positive, or if
            supplied isolation windows contain NaN, infinite values, or negative offsets.
        """
        if self.prec_charge_required:
            if prec_charge is None:
                raise ValueError("Precursor charge is required but was not provided")
            charge = torch.as_tensor(prec_charge)
            if not torch.isfinite(charge).all() or (charge <= 0).any():
                raise ValueError("Precursor charge must be finite and positive")
        if self.prec_mz_required:
            if prec_mz is None:
                raise ValueError("Precursor mz is required but was not provided")
            mz = torch.as_tensor(prec_mz)
            if not torch.isfinite(mz).all() or (mz <= 0).any():
                raise ValueError("Precursor mz must be finite and positive")
        if self.isolation_windows_required and isolation_windows is not None:
            validate_isolation_window_tensor(torch.as_tensor(isolation_windows))

    def align(
        self, preds: torch.Tensor | list[torch.Tensor], targets: torch.Tensor | list[torch.Tensor]
    ) -> MassAlignment:
        """Align each prediction with its target before applying a confidence cutoff.

        Parameters
        ----------
        preds, targets : torch.Tensor or list of torch.Tensor
            Paired token sequences at the lengths used by the metric. Special tokens
            are excluded from residue counts and cumulative masses.

        Returns
        -------
        MassAlignment
            Counts reusable across metrics with the same inputs, alphabet and NOVOR tolerances.
        """
        target_lengths, pred_lengths, matched = np.empty((3, len(targets)), dtype=np.int64)
        for i, target in enumerate(targets):
            target_masses = self._token_masses(target)
            pred = preds[i]
            pred_masses = self._token_masses(pred.unsqueeze(0) if pred.ndim == 0 else pred)
            target_lengths[i] = len(target_masses)
            pred_lengths[i] = len(pred_masses)
            matched[i] = self._novor_match(target_masses, pred_masses)
        return MassAlignment(target_lengths, pred_lengths, matched)

    def aa_pep_matching(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        conf: torch.Tensor | np.ndarray | list[float] | None,
        threshold: float | None,
        *,
        alignment: MassAlignment | None = None,
    ) -> tuple[int, int, int, int, int]:
        if alignment is None:
            alignment = self.align(preds, targets)
        return alignment.counts(conf, threshold)

    # Adapted from https://github.com/Noble-Lab/casanovo/blob/main/casanovo/denovo/evaluate.py
    def _compute_precision_recall(
        self,
        targets: torch.Tensor | list[torch.Tensor],
        preds: torch.Tensor | list[torch.Tensor],
        conf: torch.Tensor | list[float] | None = None,
        threshold: float | None = None,
        *,
        alignment: MassAlignment | None = None,
    ) -> tuple[float, float, float, float]:
        """Calculate precision and recall at peptide- and AA-level.

        Args:
            targets: Target peptides.
            preds: Model predicted peptides.
            conf: Optional model confidence.
            threshold: Optional confidence threshold.
        """
        n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep = self.aa_pep_matching(
            preds, targets, conf, threshold, alignment=alignment
        )

        pep_recall = n_match_pep / len(targets)
        aa_recall = n_match_aa / n_targ_aa

        if n_pred_pep == 0:
            pep_precision = 1.0
            aa_prec = 1.0
        else:
            pep_precision = n_match_pep / n_pred_pep
            aa_prec = n_match_aa / n_pred_aa

        return aa_prec, aa_recall, pep_recall, pep_precision

    def _token_masses(self, sequence: torch.Tensor) -> list[float]:
        """Convert a sequence to token masses, excluding metric special tokens."""
        return [
            self.alphabet.idx_to_mass[token]
            for token in sequence.tolist()
            if token not in self.alphabet.special_indices
        ]

    def _novor_match(
        self,
        masses_targ: list[float],
        masses_pred: list[float],
    ) -> int:
        """Number of AA matches with novor method."""
        n = 0

        cum_mass_targ = np.cumsum(masses_targ)
        cum_mass_pred = np.cumsum(masses_pred)

        i, j = 0, 0
        while i < len(masses_targ) and j < len(masses_pred):
            if abs(cum_mass_targ[i] - cum_mass_pred[j]) < self.cum_mass_threshold:
                n += int(abs(masses_targ[i] - masses_pred[j]) < self.ind_mass_threshold)
                i += 1
                j += 1
            elif cum_mass_pred[j] > cum_mass_targ[i]:
                i += 1
            else:
                j += 1
        return n


class MassAUC(MassMetrics):
    def __init__(self, alphabet: Alphabet, **kwargs) -> None:
        super().__init__(alphabet, **kwargs)

    @property
    def conf_required(self) -> bool:
        return True

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return False

    def calc_auc(
        self,
        targs: torch.Tensor,
        preds: torch.Tensor,
        conf: torch.Tensor,
        *,
        alignment: MassAlignment | None = None,
    ) -> float:
        """Calculate the peptide-level AUC."""
        if conf is None:
            raise ValueError("Confidence vector is not provided")
        assert targs.dim() == 2
        assert preds.dim() == 2
        assert conf.dim() == 1
        assert targs.size(0) == preds.size(0)
        assert targs.shape[0] > 2, f"targs must have at least 2 samples, is instead: {targs.shape[0]}"
        x, y = self._get_pr_curve(targs, preds, conf, alignment=alignment)
        recall, precision = np.array(x)[::-1], np.array(y)[::-1]

        width = recall[1:] - recall[:-1]
        height = np.minimum(precision[1:], precision[:-1])
        top = np.maximum(precision[1:], precision[:-1])
        side = top - height
        return (width * height).sum() + 0.5 * (side * width).sum()

    def _get_pr_curve(
        self,
        targs: torch.Tensor,
        preds: torch.Tensor,
        conf: torch.Tensor,
        N: int = 20,  # noqa: N803
        *,
        alignment: MassAlignment | None = None,
    ) -> tuple[list[float], list[float]]:
        """Compute precision-recall curve at N threshold points.

        Args:
            targs: Target sequences
            preds: Predicted sequences
            conf: Confidence scores
            N: Number of points to sample on the curve

        Returns:
            Tuple of (recall_values, precision_values)
        """
        recall_values, precision_values = [], []

        ranked_indices = torch.where(~conf.isnan())[0]
        sorted_idx = ranked_indices[conf[ranked_indices].argsort()]

        # Sample N evenly-spaced thresholds plus the maximum
        n_samples = sorted_idx.shape[0]
        if n_samples == 0:
            return [0.0], [1.0]
        sample_positions = (n_samples * np.arange(N) / N).astype(int)
        sampled_idx = torch.cat((sorted_idx[sample_positions], sorted_idx[-1:])).cpu()

        if len(conf) < len(targs):
            raise IndexError(f"Only {len(conf)} confidence scores for {len(targs)} peptide pairs")
        if alignment is None:
            alignment = self.align(preds, targs)
        matches = alignment.peptide_matches
        emitted = alignment.pred_lengths > 0
        if not alignment.target_lengths.any():
            raise ZeroDivisionError("Cannot compute precision-recall without any target amino acids")
        scores = conf.detach().cpu()
        paired_scores = scores[: len(targs)]
        for threshold in scores[sampled_idx]:
            accepted = emitted & (paired_scores >= threshold).numpy()
            n_correct = np.count_nonzero(matches & accepted)
            n_emitted = np.count_nonzero(accepted)
            recall_values.append(n_correct / len(preds))
            precision_values.append(n_correct / n_emitted if n_emitted else 1.0)

        return recall_values, precision_values

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError("MassAUC cannot be computed in batches via the .update() method.")

    def compute(self) -> Any:
        """Not available: MassAUC needs the whole dataset, see ``compute_unbatched``."""
        raise NotImplementedError("MassAUC cannot be computed from batch state; use compute_unbatched().")

    def compute_unbatched(  # noqa: PLR0913 - shared metric inputs plus the optional NOVOR alignment
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
        *,
        alignment: MassAlignment | None = None,
    ) -> float:
        if conf is None:
            raise ValueError("Confidence vector is not provided")

        preds, targets = self.pad_and_stack_sequences(preds, targets)
        return self.calc_auc(targets, preds, conf, alignment=alignment)

    def reset(self) -> None:
        super().reset()


class MassRecallAtFDR(MassMetrics):
    def __init__(self, alphabet: Alphabet, fdr: float = 0.05, **kwargs) -> None:
        super().__init__(alphabet, **kwargs)
        self.fdr = fdr

    @property
    def conf_required(self) -> bool:
        return True

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return False

    def find_recall_at_fdr(
        self,
        matches: list[bool] | np.ndarray,
        scores: list[float] | np.ndarray | torch.Tensor,
    ) -> tuple[float, float]:
        """Find an inclusive score cutoff from precomputed peptide matches.

        Parameters
        ----------
        matches, scores : array-like
            Match flags and scores for the same labelled spectra.

        Returns
        -------
        tuple of float
            Recall and lowest cutoff satisfying the configured FDR; infinity accepts nothing.
        """
        scores = np.asarray(scores)
        if not len(scores):
            return 0.0, float("inf")
        order = scores.argsort()[::-1]
        scores = scores[order]
        true_positives = np.cumsum(np.asarray(matches)[order])

        # Equal scores must be accepted together; cumulative precision can recover.
        score_changes = np.flatnonzero(scores[:-1] != scores[1:])
        threshold_indices = np.append(score_changes, len(scores) - 1)
        precision = true_positives[threshold_indices] / (threshold_indices + 1)
        valid_indices = threshold_indices[precision >= 1 - self.fdr]
        if not len(valid_indices):
            return 0.0, float("inf")
        index = valid_indices[-1]
        recall = true_positives[index] / len(scores)
        return float(recall), float(scores[index])

    def get_peptide_matches(
        self,
        targets: torch.Tensor | list[torch.Tensor],
        predictions: torch.Tensor | list[torch.Tensor],
    ) -> list[bool]:
        """Compare modified peptides using the existing residue-mass tolerances.

        Parameters
        ----------
        targets, predictions : torch.Tensor or list of torch.Tensor
            Label and prediction tokens for the same spectra.

        Returns
        -------
        list of bool
            Full peptide matches, reusable across pooled and group calculations.
        """
        predictions, targets = self.pad_and_stack_sequences(predictions, targets)
        if len(targets) != len(predictions):
            raise ValueError("Each target must have a corresponding prediction")
        return self.align(predictions, targets).peptide_matches.tolist()

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError("MassRecallAtFDR cannot be computed in batches via the .update() method.")

    def compute(self) -> Any:
        """Not available: MassRecallAtFDR needs the whole dataset, see ``compute_unbatched``."""
        raise NotImplementedError("MassRecallAtFDR cannot be computed from batch state; use compute_unbatched().")

    def compute_unbatched(  # noqa: PLR0913 - shared metric inputs plus the optional NOVOR alignment
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None,
        prec_charge: torch.Tensor | None,
        conf: torch.Tensor | None,
        *,
        alignment: MassAlignment | None = None,
    ) -> dict[str, float]:
        """Match the complete labelled population at the configured FDR.

        Returns
        -------
        dict of str to float
            Recall and inclusive score threshold for all supplied spectra.
        """
        matches = self.get_peptide_matches(targets, preds) if alignment is None else alignment.peptide_matches
        recall, threshold = self.find_recall_at_fdr(matches, conf)
        return {"recall": recall, "threshold": threshold}

    def reset(self) -> None:
        super().reset()


class MassPrecisionRecall(MassMetrics):
    def __init__(self, alphabet: Alphabet, threshold: float = 0, **kwargs) -> None:
        super().__init__(alphabet, **kwargs)
        self.threshold = threshold

    @property
    def conf_required(self) -> bool:
        return True

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return False

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        raise NotImplementedError("MassPrecisionRecall cannot be computed in batches via the .update() method.")

    def compute(self) -> Any:
        """Not available: MassPrecisionRecall needs the whole dataset, see ``compute_unbatched``."""
        raise NotImplementedError("MassPrecisionRecall cannot be computed from batch state; use compute_unbatched().")

    def compute_unbatched(  # noqa: PLR0913 - shared metric inputs plus the optional NOVOR alignment
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
        *,
        alignment: MassAlignment | None = None,
    ) -> dict[str, float]:
        if conf is None:
            raise ValueError("Confidence vector is not provided")

        preds, targets = self.pad_and_stack_sequences(preds, targets)
        aa_prec, aa_recall, pep_recall, pep_precision = self._compute_precision_recall(
            targets, preds, conf, self.threshold, alignment=alignment
        )

        return {
            "aa_prec": aa_prec,
            "aa_recall": aa_recall,
            "pep_recall": pep_recall,
            "pep_precision": pep_precision,
        }

    def reset(self) -> None:
        super().reset()


class MassPrecisionRecallBatched(MassMetrics):
    """Functionally equivalent to MassPrecisionRecall, but we can run it in batches."""

    def __init__(self, alphabet: Alphabet, threshold: float = 0, **kwargs) -> None:
        super().__init__(alphabet, **kwargs)
        self.threshold = threshold
        self.add_state("n_targ_aa", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("n_pred_aa", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("n_match_aa", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("n_pred_pep", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("n_match_pep", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("n_targ_pep", default=torch.tensor(0), dist_reduce_fx="sum")

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    @override
    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | list[torch.Tensor] | None = None,
        prec_charge: torch.Tensor | list[torch.Tensor] | None = None,
        conf: torch.Tensor | list[float] | None = None,
        *,
        alignment: MassAlignment | None = None,
    ) -> None:
        n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep = self.aa_pep_matching(
            preds, targets, conf, self.threshold, alignment=alignment
        )

        self.n_targ_aa += n_targ_aa
        self.n_pred_aa += n_pred_aa
        self.n_match_aa += n_match_aa
        self.n_pred_pep += n_pred_pep
        self.n_match_pep += n_match_pep
        self.n_targ_pep += len(targets)

    def compute(
        self,
    ) -> dict[str, torch.Tensor | float]:
        pep_recall = self.n_match_pep.float() / self.n_targ_pep.float()
        aa_recall = self.n_match_aa.float() / self.n_targ_aa.float()

        if self.n_pred_pep == 0:
            pep_precision = 1.0
            aa_prec = 1.0
        else:
            pep_precision = self.n_match_pep.float() / self.n_pred_pep.float()
            aa_prec = self.n_match_aa.float() / self.n_pred_aa.float()

        return {
            "aa_prec": aa_prec,
            "aa_recall": aa_recall,
            "pep_recall": pep_recall,
            "pep_precision": pep_precision,
        }

    def reset(self) -> None:
        super().reset()
        self.n_targ_aa = torch.tensor(0, device=self.n_targ_aa.device)
        self.n_pred_aa = torch.tensor(0, device=self.n_pred_aa.device)
        self.n_match_aa = torch.tensor(0, device=self.n_match_aa.device)
        self.n_pred_pep = torch.tensor(0, device=self.n_pred_pep.device)
        self.n_match_pep = torch.tensor(0, device=self.n_match_pep.device)
        self.n_targ_pep = torch.tensor(0, device=self.n_targ_pep.device)


class MassMatchesPrecursor(MassMetrics):
    def __init__(
        self,
        alphabet: Alphabet,
        match_tolerance: float = 50,  # in ppm
        **kwargs,
    ) -> None:
        super().__init__(alphabet, **kwargs)
        self.add_state("matches_truth", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("matches_preds", default=torch.tensor(0.0), dist_reduce_fx="sum")

        self.add_state(
            "delta_mass_ppm_truth_isotope_0",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "delta_mass_ppm_truth_isotope_1",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )

        self.add_state(
            "delta_mass_ppm_preds_isotope_0",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "delta_mass_ppm_preds_isotope_1",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )

        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

        self.match_tolerance = match_tolerance

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return True

    @property
    def prec_charge_required(self) -> bool:
        return True

    @property
    def is_batchable(self) -> bool:
        return True

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | list[torch.Tensor] | None = None,
        prec_charge: torch.Tensor | list[torch.Tensor] | None = None,
        conf: torch.Tensor | list[float] | None = None,
    ) -> None:
        self._validate_precursor_inputs(prec_mz, prec_charge)

        if not isinstance(prec_mz, torch.Tensor):
            prec_mz = torch.tensor(prec_mz)
        if not isinstance(prec_charge, torch.Tensor):
            prec_charge = torch.tensor(prec_charge)

        preds, targets = self.pad_and_stack_sequences(preds, targets)

        matches_truth, delta_mass_ppm_truth = self.batched_matches_precursor(targets, prec_mz, prec_charge)
        matches_preds, delta_mass_ppm_preds = self.batched_matches_precursor(preds, prec_mz, prec_charge)

        self.matches_truth += matches_truth.sum()
        self.matches_preds += matches_preds.sum()

        self.delta_mass_ppm_truth_isotope_0 += delta_mass_ppm_truth[:, 0].sum()
        self.delta_mass_ppm_truth_isotope_1 += delta_mass_ppm_truth[:, 1].sum()

        self.delta_mass_ppm_preds_isotope_0 += delta_mass_ppm_preds[:, 0].sum()
        self.delta_mass_ppm_preds_isotope_1 += delta_mass_ppm_preds[:, 1].sum()

        self.count += targets.shape[0]

    def compute(self) -> dict[str, torch.Tensor]:
        return {
            "matches_truth": self.matches_truth.float() / self.count.float(),
            "matches_preds": self.matches_preds.float() / self.count.float(),
            "delta_mass_ppm_truth_isotope_0": self.delta_mass_ppm_truth_isotope_0.float() / self.count.float(),
            "delta_mass_ppm_truth_isotope_1": self.delta_mass_ppm_truth_isotope_1.float() / self.count.float(),
            "delta_mass_ppm_preds_isotope_0": self.delta_mass_ppm_preds_isotope_0.float() / self.count.float(),
            "delta_mass_ppm_preds_isotope_1": self.delta_mass_ppm_preds_isotope_1.float() / self.count.float(),
        }

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        self.matches_truth = torch.tensor(0.0, device=self.matches_truth.device)
        self.delta_mass_ppm_truth_isotope_0 = torch.tensor(0.0, device=self.delta_mass_ppm_truth_isotope_0.device)
        self.delta_mass_ppm_truth_isotope_1 = torch.tensor(0.0, device=self.delta_mass_ppm_truth_isotope_1.device)
        self.matches_preds = torch.tensor(0.0, device=self.matches_preds.device)
        self.delta_mass_ppm_preds_isotope_0 = torch.tensor(0.0, device=self.delta_mass_ppm_preds_isotope_0.device)
        self.delta_mass_ppm_preds_isotope_1 = torch.tensor(0.0, device=self.delta_mass_ppm_preds_isotope_1.device)
        self.count = torch.tensor(0, device=self.count.device)

    def _mass_errors_ppm(
        self,
        sequences: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
    ) -> torch.Tensor:
        """Apply isotope offsets in double precision to the alphabet's float32 precursor m/z."""
        # MPS supports float32 peptide masses. Apply the double-precision ppm arithmetic on CPU there.
        ppm_device = torch.device("cpu") if sequences.device.type == "mps" else sequences.device
        isotopes = torch.tensor(
            list(range(self.isotope_error_range[0], self.isotope_error_range[1] + 1)),
            dtype=torch.float64,
            device=ppm_device,
        )
        if sequences.size(1) == 0:
            return isotopes.new_full((len(sequences), len(isotopes)), torch.inf)
        if len(isotopes) and ((prec_charge == 0).any() or (prec_mz == 0).any()):
            raise ZeroDivisionError("Cannot calculate ppm error with zero precursor m/z or charge")
        peptide_charges = prec_charge.long().to(sequences.device)
        # Accelerator reductions can change single-peptide rounding at the ppm cutoff.
        batch_size = max(len(sequences), 1) if sequences.device.type == "cpu" else 1
        theoretical = (
            torch.cat(
                [
                    self.alphabet.calc_mass_batch_from_tokens(batch, batch_charges)
                    for batch, batch_charges in zip(
                        sequences.split(batch_size), peptide_charges.split(batch_size), strict=True
                    )
                ]
            )
            .to(ppm_device)
            .double()
        )
        observed = prec_mz.to(ppm_device).double().unsqueeze(1)
        adjusted = observed - isotopes * MASS_ISOTOPE / prec_charge.to(ppm_device).double().unsqueeze(1)
        return ((theoretical.unsqueeze(1) - adjusted) / observed * 1e6).abs()

    def matches_precursor(
        self,
        seq: torch.Tensor,
        prec_mz: float,
        prec_charge: int,
    ) -> tuple[bool, list[float]]:
        """Check if a sequence matches the precursor mass within some tolerance."""
        assert isinstance(seq, torch.Tensor)
        assert seq.dim() == 1
        device = torch.device("cpu") if seq.device.type == "mps" else seq.device
        errors = self._mass_errors_ppm(
            seq.unsqueeze(0),
            torch.tensor([prec_mz], dtype=torch.float64, device=device),
            torch.tensor([prec_charge], dtype=torch.float64, device=device),
        )[0]
        return bool((errors < self.match_tolerance).any()), errors.tolist()

    def batched_matches_precursor(
        self,
        tokenized_sequences: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        errors = self._mass_errors_ppm(tokenized_sequences, prec_mz, prec_charge)
        matches = (errors < self.match_tolerance).any(dim=1)
        device = tokenized_sequences.device
        dtype = torch.float32 if device.type == "mps" else torch.get_default_dtype()
        return matches.to(device), errors.to(dtype).to(device)


class PrecursorMatchRate(MassMetrics):
    """Fraction of predicted peptides whose theoretical m/z matches the precursor.

    The match reuses :func:`alphanovo.utils.window_scoring.compute_isotope_adjusted_precursor_bounds` in either
    ``'ppm'`` or ``'window'`` mode, so it is identical to the precursor match applied
    during decoding and beam-confidence scoring.

    Parameters
    ----------
    alphabet : Alphabet
        Token-to-mass mapping.
    match_mode : str
        ``'ppm'`` or ``'window'``. ``'window'`` uses the per-spectrum isolation window.
    precursor_mass_tol : float
        Ppm tolerance used in ``'ppm'`` mode.
    isotope_error_range : tuple[int, int]
        Inclusive isotope-error range to consider.

    Notes
    -----
    State is reduced with ``dist_reduce_fx="sum"`` and kept on-device during ``update``,
    so the metric aggregates correctly under distributed training.
    """

    def __init__(
        self,
        alphabet: Alphabet,
        *,
        match_mode: str,
        precursor_mass_tol: float,
        isotope_error_range: tuple[int, int],
        max_len: int = 100,
    ) -> None:
        super().__init__(alphabet, isotope_error_range=list(isotope_error_range), max_len=max_len)
        if match_mode not in ("ppm", "window"):
            raise ValueError(f"PrecursorMatchRate supports 'ppm' or 'window', got {match_mode!r}.")
        self.match_mode = match_mode
        self.precursor_mass_tol = precursor_mass_tol
        self.add_state("matches_preds", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return True

    @property
    def prec_charge_required(self) -> bool:
        return True

    @property
    def isolation_windows_required(self) -> bool:
        return self.match_mode == "window"

    def update(  # noqa: PLR0913
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | list[torch.Tensor] | None = None,
        prec_charge: torch.Tensor | list[torch.Tensor] | None = None,
        conf: torch.Tensor | list[float] | None = None,
        isolation_windows: torch.Tensor | None = None,
    ) -> None:
        """Accumulate precursor-match counts for a prediction batch.

        Parameters
        ----------
        preds : torch.Tensor or list[torch.Tensor]
            Predicted peptide token sequences.
        targets : torch.Tensor or list[torch.Tensor]
            Target sequences; accepted for the shared metric interface.
        prec_mz : torch.Tensor or list[torch.Tensor] or None
            Observed precursor m/z values.
        prec_charge : torch.Tensor or list[torch.Tensor] or None
            Precursor charge states.
        conf : torch.Tensor or list[float] or None
            Confidence scores; accepted for the shared metric interface.
        isolation_windows : torch.Tensor or None
            Per-spectrum ``[target_mz, lower_offset, upper_offset]`` values for
            window matching.

        Notes
        -----
        Counts remain on the input device and use sum reduction across processes.
        """
        self._validate_precursor_inputs(prec_mz, prec_charge, isolation_windows)

        if not isinstance(prec_mz, torch.Tensor):
            prec_mz = torch.tensor(prec_mz)
        if not isinstance(prec_charge, torch.Tensor):
            prec_charge = torch.tensor(prec_charge)

        preds, _ = self.pad_and_stack_sequences(preds, preds)
        prec_mz = prec_mz.to(device=preds.device, dtype=torch.float32)
        prec_charge = prec_charge.to(device=preds.device, dtype=torch.float32)

        calc_mz = self.alphabet.calc_mass_batch_from_tokens(preds, prec_charge)
        precursors = torch.stack([torch.zeros_like(prec_mz), prec_charge, prec_mz], dim=-1)
        if isolation_windows is not None:
            isolation_windows = isolation_windows.to(device=preds.device, dtype=torch.float32)

        # Strict window mode: absent windows raise IsolationWindowMissing here rather than
        # falling back to ppm bounds. NaN rows are already rejected at collate time.
        lower_bounds, upper_bounds = compute_isotope_adjusted_precursor_bounds(
            precursors=precursors,
            isolation_windows=isolation_windows,
            precursor_mass_tol=self.precursor_mass_tol,
            isotope_error_range=(self.isotope_error_range[0], self.isotope_error_range[1]),
            precursor_match_mode=self.match_mode,
            device=calc_mz.device,
            dtype=calc_mz.dtype,
        )
        matched = ((calc_mz[:, None] >= lower_bounds) & (calc_mz[:, None] <= upper_bounds)).any(dim=1)
        self.matches_preds += matched.sum()
        self.count += matched.shape[0]

    def compute(self) -> torch.Tensor:
        """Compute the fraction of predictions matching their precursor.

        Returns
        -------
        torch.Tensor
            Scalar match rate, or ``NaN`` when no predictions were accumulated.
        """
        if int(self.count) == 0:
            return torch.tensor(float("nan"), device=self.matches_preds.device)
        return self.matches_preds.float() / self.count.float()

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        self.matches_preds = torch.tensor(0.0, device=self.matches_preds.device)
        self.count = torch.tensor(0, device=self.count.device)


class MassER(MassMetrics):
    """Compute mass-equivalent amino acid error rate.

    This metric converts peptide sequences to their mass-equivalent representations
    (where amino acids with identical masses are considered equivalent) before
    computing the Word Error Rate (WER) using the Jiwer library.

    The mass-equivalent representation ensures that, for example:
    - I (Isoleucine) and L (Leucine) are treated as identical (both 113.08 Da)

    This is more appropriate for mass spectrometry applications where mass
    differences are what's measured, not the exact amino acid identity.

    The error rate is computed as:
        ER = (S + D + I) / N
    where:
        S = number of substitutions
        D = number of deletions
        I = number of insertions
        N = number of amino acids in reference sequence

    For distributed training, error rates are summed across all GPUs and divided
    by the total count to produce consistent metrics.

    Returns
    -------
        torch.Tensor: 0-dim scalar tensor with the error rate between 0.0 (perfect
        match) and >1.0 (more errors than AAs)
    """

    def __init__(self, alphabet: Alphabet, **kwargs) -> None:
        super().__init__(alphabet, **kwargs)
        self.add_state("aa_er", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")

    @property
    def conf_required(self) -> bool:
        return False

    @property
    def prec_mz_required(self) -> bool:
        return False

    @property
    def prec_charge_required(self) -> bool:
        return False

    @property
    def is_batchable(self) -> bool:
        return True

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        aa_er = self.batched_aa_er(targets, preds)
        self.aa_er += torch.sum(aa_er)
        self.count += targets.shape[0]

    def compute(self) -> torch.Tensor:
        return self.aa_er.float() / self.count.float()

    def reset(self) -> None:
        super().reset()
        self.aa_er = torch.tensor(0.0, device=self.aa_er.device)
        self.count = torch.tensor(0, device=self.count.device)

    def batched_aa_er(self, tokenized_truth: torch.Tensor, tokenized_preds: torch.Tensor) -> torch.Tensor:
        er = [self.compute_aa_er(tokenized_truth[i], tokenized_preds[i]) for i in range(tokenized_truth.shape[0])]
        return torch.tensor(er, device=tokenized_truth.device)

    def compute_aa_er(
        self,
        peptides_truth: torch.Tensor,
        peptides_predicted: torch.Tensor,
    ) -> float:
        """Compute amino-acid level error-rate.

        Args:
            peptides_truth: 1D tensor of token indices for ground truth
            peptides_predicted: 1D tensor of token indices for prediction

        Returns:
            Error rate as a float (0.0 = perfect, >1.0 = more errors than AAs)

        Raises:
            TypeError: If inputs are not torch.Tensors
            ValueError: If tensors are not 1D
        """
        if not isinstance(peptides_truth, torch.Tensor):
            raise TypeError(f"peptides_truth must be a tensor, got: {type(peptides_truth)}")
        if not isinstance(peptides_predicted, torch.Tensor):
            raise TypeError(f"peptides_predicted must be a tensor, got: {type(peptides_predicted)}")

        if peptides_truth.dim() != 1 or peptides_predicted.dim() != 1:
            raise ValueError(
                f"Expected 1D tensors, got shapes: truth={peptides_truth.shape}, pred={peptides_predicted.shape}"
            )
        if peptides_truth.numel() == 0:
            warnings.warn(f"compute_aa_er: empty truth tensor: {peptides_truth}")
        if peptides_predicted.numel() == 0:
            warnings.warn(f"compute_aa_er: empty predicted tensor: {peptides_predicted}")
        decoded_ref = self.alphabet.decode(
            peptides_truth,
            to_mass_equivalent=True,
            remove_special_tokens=True,
        )
        decoded_hyp = self.alphabet.decode(
            peptides_predicted,
            to_mass_equivalent=True,
            remove_special_tokens=True,
        )
        if not decoded_ref:
            return 0.0 if not decoded_hyp else 1.0
        return float(
            jiwer.wer(
                reference=decoded_ref,
                hypothesis=decoded_hyp,
            )
        )
