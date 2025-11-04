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
in batches and require calling compute() directly with full dataset.
"""

import bisect
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any

import jiwer
import numpy as np
import torch
import torchmetrics
from alphabase.constants.atom import MASS_ISOTOPE

from alphanovo.tokenizers import Alphabet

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
        pass

    def pad_and_stack_sequences(
        self, preds: torch.Tensor | list[torch.Tensor], targets: torch.Tensor | list[torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Pad sequences to max_len, supporting both single tensors and lists of tensors.

        Note: if a list of tensors is provided, they are stacked into a single tensor.
        """

        def pad_single_tensor(tensor: torch.Tensor) -> torch.Tensor:
            """Pad a single tensor to max_len."""
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            return torch.nn.functional.pad(
                tensor,
                (0, self.max_len - tensor.shape[1]),
                value=self.alphabet.padding_idx,
            )

        def pad_tensor_list(tensor_list: list[torch.Tensor]) -> torch.Tensor:
            """Pad each tensor in a list to max_len and stack them."""
            padded_list = []
            for tensor in tensor_list:
                if tensor.dim() > 1:
                    for i in range(tensor.shape[0]):
                        single_tensor = tensor[i].unsqueeze(0)
                        padded = torch.nn.functional.pad(
                            single_tensor,
                            (0, self.max_len - single_tensor.shape[1]),
                            value=self.alphabet.padding_idx,
                        )
                        padded_list.append(padded.squeeze(0))
                else:
                    if len(tensor) < self.max_len:
                        padded = torch.nn.functional.pad(
                            tensor,
                            (0, self.max_len - len(tensor)),
                            value=self.alphabet.padding_idx,
                        )
                    else:
                        padded = tensor[: self.max_len]
                    padded_list.append(padded)
            return torch.stack(padded_list)

        if isinstance(preds, list) and isinstance(targets, list):
            padded_preds = pad_tensor_list(preds)
            padded_targets = pad_tensor_list(targets)
            return padded_preds, padded_targets
        if isinstance(preds, list) or isinstance(targets, list):
            raise ValueError("Both preds and targets must be either tensors or lists, not a mix")  # noqa: TRY004
        assert isinstance(preds, torch.Tensor)
        assert isinstance(targets, torch.Tensor)
        padded_preds = pad_single_tensor(preds)
        padded_targets = pad_single_tensor(targets)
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
        self.edit_distance = torchmetrics.text.EditDistance(substitution_cost=substitution_cost)
        # Add states from EditDistance metric for proper distributed reduction
        self.add_state("distances", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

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
            target (torch.Tensor): The target sequences.

        Returns
        -------
            None
        """
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        pred_strings, target_strings = (
            self.alphabet.decode(preds, to_single_char=True, remove_special_tokens=True),
            self.alphabet.decode(targets, to_single_char=True, remove_special_tokens=True),
        )

        self.edit_distance.update(pred_strings, target_strings)

    def compute(self) -> torch.Tensor:
        """Compute the final performance metric."""
        return self.edit_distance.compute()

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        # Note: distances and total are managed by edit_distance.reset()
        self.edit_distance.reset()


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
    For distributed training, this metric uses 'cat' reduction to concatenate
    results from all GPUs before computing the final mean. This ensures consistent
    metrics regardless of batch distribution across devices.
    """

    def __init__(
        self,
        metric_class: type,  # TODO: (types) clarify type
        alphabet: Alphabet,
        **metric_kwargs,
    ) -> None:
        """Initialize the wrapper metric.

        Args:
            metric_class: The torchmetrics class to wrap
            alphabet: The peptide alphabet
            **metric_kwargs: Additional arguments passed to the metric class
        """
        super().__init__(alphabet=alphabet)
        self.metric = metric_class(**metric_kwargs)
        self.add_state(
            "sequence_metrics",
            default=torch.tensor([]),
            dist_reduce_fx="cat",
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

    def _compute_sequence_metric(self, pred: torch.Tensor, tgt: torch.Tensor) -> torch.Tensor:
        """Compute metric for a single sequence pair after masking padding tokens.

        Args:
            pred: Predicted sequence tensor
            tgt: Target sequence tensor

        Returns
        -------
            torch.Tensor: Computed metric value, or 0.0 if either sequence is empty

        Raises
        ------
            ValueError: If either sequence is empty

        Notes
        -----
        Keeps tensors on their original device for proper distributed training
        support. TorchMetrics handles device management internally.
        """
        if pred.numel() == 0 or tgt.numel() == 0:
            raise ValueError("Empty sequences")

        # Keep metric on the same device as input tensors for distributed training
        self.metric = self.metric.to(pred.device)
        # Reset metric state before each computation to avoid accumulation across sequence pairs
        self.metric.reset()
        return self.metric(pred, tgt)

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """Update state after removing special tokens.

        Args:
            preds: Predicted sequence tensor
            target: Target sequence tensor

        Returns
        -------
            None

        Raises
        ------
            ValueError: If input tensors are empty or invalid
        """
        preds, targets = self.pad_and_stack_sequences(preds, targets)

        if preds.numel() == 0 or targets.numel() == 0:
            raise ValueError("Input tensors cannot be empty")

        clean_preds = self.alphabet.remove_special_tokens(preds)
        clean_target = self.alphabet.remove_special_tokens(targets)

        # Calculate metric for each pair WITHOUT re-padding
        # For distributed training consistency, we process each sequence pair
        # at its natural length. This ensures identical results regardless of
        # how sequences are grouped across GPUs.
        metric_values = []
        for pred, tgt in zip(clean_preds, clean_target, strict=False):
            # Skip empty sequences (e.g., sequences with only special tokens)
            if pred.numel() == 0 or tgt.numel() == 0:
                continue

            # Pad this specific pair to their common max length
            pair_max_len = max(pred.shape[0], tgt.shape[0])
            pred_padded = self.alphabet.pad_to_length([pred], pair_max_len)[0]
            tgt_padded = self.alphabet.pad_to_length([tgt], pair_max_len)[0]

            metric_value = self._compute_sequence_metric(pred_padded, tgt_padded)
            if not torch.isnan(metric_value) and not torch.isinf(metric_value):
                metric_values.append(metric_value)

        # If no valid metric values were computed, still update the metric with an empty tensor
        # This maintains consistency with distributed training where some GPUs might process only empty sequences
        if not metric_values:
            # Return early without updating - compute() will return mean of empty tensor which is NaN
            # The calling code should handle this appropriately
            return

        metric_values_tensor = torch.stack(metric_values)
        self.sequence_metrics = torch.cat([self.sequence_metrics, metric_values_tensor])

    def compute(self) -> torch.Tensor:
        """Compute the wrapped metric."""
        if self.sequence_metrics.numel() == 0:
            # Return 0.0 for empty metrics (e.g., all sequences were empty)
            return torch.tensor(0.0, device=self.sequence_metrics.device)
        return self.sequence_metrics.mean()

    def reset(self) -> None:
        """Reset the state of the metric."""
        super().reset()
        self.sequence_metrics = torch.tensor([], device=self.sequence_metrics.device)


class MassMetrics(AbstractPeptideMetric):
    """Peptide metrics class. Adapted from InstaNovo.

    Parameters
    ----------
    alphabet : Alphabet
        The alphabet containing token-to-mass mappings
    isotope_error_range : list[int], default=[0, 1]
        Range of isotope errors to consider when matching precursor masses.
        [0, 1] means to check both C12 (no isotope shift) and C13 (one isotope shift).
        Each isotope adds approximately 1.00335 Da to the precursor mass.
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

    def aa_pep_matching(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        conf: torch.Tensor | np.ndarray | list[float] | None,
        threshold: float | None,
    ) -> tuple[int, int, int, int, int]:
        n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep = (
            0,
            0,
            0,
            0,
            0,
        )

        if conf is None or threshold is None:
            threshold = 0
            conf = np.ones(len(preds))

        # Convert to numpy for consistent indexing
        if isinstance(conf, torch.Tensor):
            conf = conf.cpu().numpy()
        elif isinstance(conf, list):
            conf = np.array(conf)

        for i in range(len(targets)):
            targ = targets[i]
            pred = preds[i].unsqueeze(0) if preds[i].dim() == 0 else preds[i]
            conf_i = conf[i]  # type: ignore

            masses_targ = [
                self.alphabet.idx_to_mass[x.item()] for x in targ if x.item() not in self.alphabet.special_indices
            ]
            masses_pred = [
                self.alphabet.idx_to_mass[x.item()] for x in pred if x.item() not in self.alphabet.special_indices
            ]

            n_targ_aa += len(masses_targ)
            if conf_i >= threshold and len(masses_pred) > 0:
                n_pred_aa += len(masses_pred)
                n_pred_pep += 1

                n_match = self._novor_match(masses_targ, masses_pred)
                n_match_aa += n_match

                if len(masses_pred) == len(masses_targ) and len(masses_targ) == n_match:
                    n_match_pep += 1

        return n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep

    # Adapted from https://github.com/Noble-Lab/casanovo/blob/main/casanovo/denovo/evaluate.py
    def _compute_precision_recall(
        self,
        targets: torch.Tensor | list[torch.Tensor],
        preds: torch.Tensor | list[torch.Tensor],
        conf: list[float] | None = None,
        threshold: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Calculate precision and recall at peptide- and AA-level.

        Args:
            targets: Target peptides.
            predictions: Model predicted peptides.
            confidence: Optional model confidence.
            threshold: Optional confidence threshold.
        """
        n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep = self.aa_pep_matching(
            preds, targets, conf, threshold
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
    ) -> float:
        """Calculate the peptide-level AUC."""
        if conf is None:
            raise ValueError("Confidence vector is not provided")
        assert targs.dim() == 2
        assert preds.dim() == 2
        assert conf.dim() == 1
        assert targs.size(0) == preds.size(0)
        assert targs.shape[0] > 2, f"targs must have at least 2 samples, is instead: {targs.shape[0]}"
        x, y = self._get_pr_curve(targs, preds, conf)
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

        # Sort indices by confidence (ascending)
        sorted_idx = np.argsort(np.array(conf))

        # Remove NaN confidence values
        valid_mask = ~conf[sorted_idx].isnan()
        sorted_idx = sorted_idx[valid_mask]

        # Sample N evenly-spaced thresholds plus the maximum
        n_samples = sorted_idx.shape[0]
        sample_positions = (n_samples * np.arange(N) / N).astype(int)
        sampled_idx = [*sorted_idx[sample_positions], sorted_idx[-1]]

        # Compute precision/recall at each threshold
        for idx in sampled_idx:
            threshold = conf[idx]
            _, _, recall, precision = self._compute_precision_recall(targs, preds, conf, threshold)
            recall_values.append(recall)
            precision_values.append(precision)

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

    def compute(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> float:
        if conf is None:
            raise ValueError("Confidence vector is not provided")

        preds, targets = self.pad_and_stack_sequences(preds, targets)
        return self.calc_auc(targets, preds, conf)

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
        targs: torch.Tensor | list[torch.Tensor],
        preds: torch.Tensor | list[torch.Tensor],
        conf: list[float],
        fdr: float = 0.05,
    ) -> tuple[float, float]:
        """Get model recall and threshold for specified FDR."""
        conf = np.array(conf)
        order = conf.argsort()[::-1]
        matches = np.array(self._get_peptide_matches(targs, preds))
        matches = matches[order]
        conf = conf[order]

        csum = np.cumsum(matches)
        precision = csum / (np.arange(len(matches)) + 1)
        recall = csum / len(matches)

        # if precision never greater than FDR
        if all(precision < (1 - fdr)):
            # recall = 0, threshold = 1
            return 0.0, 1.0

        # bisect requires ascending order
        idx = len(precision) - bisect.bisect_right(precision[::-1], 1 - fdr) - 1
        return recall[idx], conf[idx]

    def _get_peptide_matches(
        self,
        targets: torch.Tensor,
        predictions: torch.Tensor,
    ) -> list[bool]:
        matches: list[bool] = []
        for i in range(targets.shape[0]):
            targ = targets[i]
            pred = predictions[i]

            # Convert to masses
            masses_targ = [
                self.alphabet.idx_to_mass[x.item()] for x in targ if x.item() not in self.alphabet.special_indices
            ]
            masses_pred = [
                self.alphabet.idx_to_mass[x.item()] for x in pred if x.item() not in self.alphabet.special_indices
            ]

            if len(masses_pred) == 0 or len(masses_targ) == 0:
                matches.append(False)
                continue

            n_match = self._novor_match(masses_targ, masses_pred)
            matches.append(len(masses_pred) == len(masses_targ) and len(masses_targ) == n_match)
        return matches

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None,
        prec_charge: torch.Tensor | None,
        conf: torch.Tensor | None,
    ) -> None:
        raise NotImplementedError("MassRecallAtFDR cannot be computed in batches via the .update() method.")

    def compute(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None,
        prec_charge: torch.Tensor | None,
        conf: torch.Tensor | None,
    ) -> dict[str, float]:
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        recall, threshold = self.find_recall_at_fdr(targets, preds, conf, fdr=self.fdr)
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

    def compute(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> dict[str, float]:
        if conf is None:
            raise ValueError("Confidence vector is not provided")

        preds, targets = self.pad_and_stack_sequences(preds, targets)
        aa_prec, aa_recall, pep_recall, pep_precision = self._compute_precision_recall(
            targets, preds, conf, self.threshold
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

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | list[torch.Tensor],
        prec_charge: torch.Tensor | list[torch.Tensor],
        conf: torch.Tensor | list[float],
    ) -> None:
        n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep = self.aa_pep_matching(
            preds, targets, conf, self.threshold
        )

        self.n_targ_aa += n_targ_aa
        self.n_pred_aa += n_pred_aa
        self.n_match_aa += n_match_aa
        self.n_pred_pep += n_pred_pep
        self.n_match_pep += n_match_pep
        self.n_targ_pep += len(targets)

    def compute(
        self,
    ) -> dict[str, torch.Tensor]:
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
        if prec_mz is None or prec_charge is None:
            raise ValueError("Precursor mz and precursor charge are not provided")

        if not isinstance(prec_mz, torch.Tensor):
            prec_mz = torch.tensor(prec_mz)
        if not isinstance(prec_charge, torch.Tensor):
            prec_charge = torch.tensor(prec_charge)

        if torch.any(torch.isnan(prec_mz)) or torch.any(torch.isinf(prec_mz)):
            raise ValueError("Precursor mz contains NaN or Inf values")

        if torch.any(prec_charge <= 0):  # type: ignore[unsupported-operator]
            raise ValueError(f"Precursor charge must be positive, got values: {prec_charge[prec_charge <= 0].tolist()}")  # type: ignore[unsupported-operator]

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

    def matches_precursor(
        self,
        seq: torch.Tensor,
        prec_mz: float,
        prec_charge: int,
    ) -> tuple[bool, list[float]]:
        """Check if a sequence matches the precursor mass within some tolerance."""
        assert isinstance(seq, torch.Tensor)
        assert seq.dim() == 1
        if seq.numel() == 0:
            return False, [float("inf")] * len(
                range(
                    self.isotope_error_range[0],
                    self.isotope_error_range[1] + 1,
                )
            )

        seq_mz = self._mass(seq, charge=prec_charge)
        delta_mass_ppm = [
            self._calc_mass_error(seq_mz, prec_mz, prec_charge, isotope)
            for isotope in range(
                self.isotope_error_range[0],
                self.isotope_error_range[1] + 1,
            )
        ]
        return any(abs(d) < self.match_tolerance for d in delta_mass_ppm), [abs(d) for d in delta_mass_ppm]

    def batched_matches_precursor(
        self,
        tokenized_sequences: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        matches = []
        delta_mass_ppm = []
        for i in range(tokenized_sequences.shape[0]):
            tokens = tokenized_sequences[i]
            matches_seq, delta_mass_ppm_seq = self.matches_precursor(
                tokens,
                prec_mz[i].item(),
                prec_charge[i].item(),
            )
            matches.append(matches_seq)
            delta_mass_ppm.append(delta_mass_ppm_seq)
        return torch.tensor(matches), torch.tensor(delta_mass_ppm)

    def _mass(self, seq_tokens: torch.Tensor, charge: int) -> float:
        """Calculate a peptide's m/z from a 1D tensor of token indices."""
        if charge <= 0:
            raise ValueError(f"Charge must be positive to calculate m/z. Received: {charge}")

        seq_tokens_batch = seq_tokens.unsqueeze(0)
        charges_tensor = torch.tensor([charge], dtype=torch.long, device=seq_tokens.device)

        mz_value_tensor = self.alphabet.calc_mass_batch_from_tokens(seq_tokens_batch, charges_tensor)
        return float(mz_value_tensor.item())

    def _calc_mass_error(
        self,
        mz_theoretical: float,
        mz_measured: float,
        charge: int,
        isotope: int = 0,
    ) -> float:
        """Calculate the mass error between theoretical and actual mz in ppm."""
        return float((mz_theoretical - (mz_measured - isotope * MASS_ISOTOPE / charge)) / mz_measured * 10**6)


class MassER(MassMetrics):
    """Compute mass-equivalent amino acid error rate.

    This metric converts peptide sequences to their mass-equivalent representations
    (where amino acids with identical masses are considered equivalent) before
    computing the Word Error Rate (WER) using the Jiwer library.

    The mass-equivalent representation ensures that, for example:
    - I (Isoleucine) and L (Leucine) are treated as identical (both 113.08 Da)
    - Q (Glutamine) and K (Lysine) are treated as identical (both 128.09 Da)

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
        float: Error rate between 0.0 (perfect match) and >1.0 (more errors than AAs)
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
            ValueError: If tensors are not 1D or have unexpected types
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
