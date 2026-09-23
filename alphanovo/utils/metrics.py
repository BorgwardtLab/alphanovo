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

Mass-based metrics use the NOVOR matching algorithm (cumulative mass alignment).
They measure mass-equivalence at the configured tolerances, not chemical identity:
I/L have identical masses; K/Q differ by about 0.0364 Da but fall within the
default 0.1 Da individual tolerance. Cumulative differences must also remain
below 0.5 Da. Generic terminal deltas fold into adjacent residues only at their
declared terminus, so terminal and first/last-residue spellings can be
mass-equivalent without establishing identical modification chemistry.

All metrics inherit from AbstractPeptideMetric and follow the torchmetrics API:
    metric = MetricClass(alphabet=alphabet)
    metric.update(preds, targets)
    result = metric.compute()
    metric.reset()

Some metrics (MassAUC, MassPrecisionRecall, MassRecallAtFDR) cannot be computed
in batches; call compute_unbatched() with the full dataset instead of update()/compute().
"""

import warnings
from abc import ABC, abstractmethod
from collections import Counter
from collections.abc import Sequence
from typing import Any, cast

import jiwer
import numpy as np
import torch
import torchmetrics
from alphabase.constants.atom import MASS_ISOTOPE
from torchmetrics.functional.text import edit_distance

from alphanovo.tokenizers import Alphabet
from alphanovo.utils.window_scoring import (
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_tensor,
)

# Set of metrics that cannot be processed in batches via the .update() method.
UNBATCHABLE_METRICS = ["MassAUC", "MassPrecisionRecall", "MassRecallAtFDR"]


class PeptideMassView:
    """Resolve tokens to residue masses, folding terminal deltas into adjacent residues.

    Parameters
    ----------
    alphabet : Alphabet
        Token semantics. Generic terminal modifications contribute mass but are
        not separate amino acids. Residue-specific terminal tokens already
        include their residue mass and must occupy their declared terminus.

    Notes
    -----
    This scoring view leaves token identities and chemical annotations intact.
    Misplaced or residue-free terminal tokens remain emitted, unmatchable masses.
    The view holds no metric state or device tensors; distributed metric states
    remain managed by the calling torchmetrics metric.
    """

    def __init__(self, alphabet: Alphabet) -> None:
        self.masses = alphabet.idx_to_mass
        self.unknown = alphabet.unk_idx
        self.special = frozenset(alphabet.special_indices - {self.unknown})
        self.nterm = frozenset(alphabet.possible_n_term_mod_tokens.tolist())
        self.cterm = frozenset(alphabet.possible_c_term_mod_tokens.tolist())
        self.terminal = self.nterm | self.cterm
        self.residue_nterm = frozenset(
            token for token, name in alphabet.idx_to_tok.items() if "^" in name and "_N-term" in name
        )
        self.residue_cterm = frozenset(
            token for token, name in alphabet.idx_to_tok.items() if "^" in name and "_C-term" in name
        )

    def __call__(self, tokens: Sequence[int]) -> list[float]:
        row = [token for token in tokens if token not in self.special]
        if not row:
            return []
        start, end = 0, len(row)
        while start < end and row[start] in self.nterm:
            start += 1
        while end > start and row[end - 1] in self.cterm:
            end -= 1
        if start == end:
            return [float("nan")]
        masses = [
            float("nan")
            if (
                token == self.unknown
                or token in self.terminal
                or (token in self.residue_nterm and index != start)
                or (token in self.residue_cterm and index != end - 1)
            )
            else float(self.masses[token])
            for index, token in enumerate(row[start:end], start=start)
        ]
        masses[0] += sum(self.masses[token] for token in row[:start])
        masses[-1] += sum(self.masses[token] for token in row[end:])
        return masses


def mass_aa_match_count(
    target_masses: Sequence[float],
    prediction_masses: Sequence[float],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> int:
    """Count amino-acid matches using Novor cumulative-mass alignment.

    Parameters
    ----------
    target_masses : Sequence[float]
        Reference residue masses with terminal modifications folded in.
    prediction_masses : Sequence[float]
        Predicted residue masses. Unknown residues retain nonfinite masses.
    cum_mass_threshold : float
        Exclusive tolerance in Da for aligned cumulative masses.
    ind_mass_threshold : float
        Exclusive tolerance in Da for individual aligned residue masses.

    Returns
    -------
    int
        Number of aligned residues satisfying both mass tolerances.
    """
    matches = 0
    target_cumulative = np.cumsum(target_masses)
    prediction_cumulative = np.cumsum(prediction_masses)

    target_idx, prediction_idx = 0, 0
    while target_idx < len(target_masses) and prediction_idx < len(prediction_masses):
        if abs(target_cumulative[target_idx] - prediction_cumulative[prediction_idx]) < cum_mass_threshold:
            matches += int(abs(target_masses[target_idx] - prediction_masses[prediction_idx]) < ind_mass_threshold)
            target_idx += 1
            prediction_idx += 1
        elif prediction_cumulative[prediction_idx] > target_cumulative[target_idx]:
            target_idx += 1
        else:
            prediction_idx += 1
    return matches


def mass_peptide_match(
    target_masses: Sequence[float],
    prediction_masses: Sequence[float],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> bool:
    """Determine whether two peptides match under NOVOR mass tolerances.

    Parameters
    ----------
    target_masses : collections.abc.Sequence[float]
        Amino-acid masses for the target peptide.
    prediction_masses : collections.abc.Sequence[float]
        Amino-acid masses for the predicted peptide.
    cum_mass_threshold : float, default=0.5
        Exclusive tolerance in Daltons for cumulative-mass alignment.
    ind_mass_threshold : float, default=0.1
        Exclusive tolerance in Daltons for an aligned amino-acid match.

    Returns
    -------
    bool
        ``True`` when both non-empty peptides have equal length and every
        amino acid matches under NOVOR alignment.
    """
    if len(target_masses) == 0 or len(target_masses) != len(prediction_masses):
        return False
    return len(target_masses) == mass_aa_match_count(
        target_masses,
        prediction_masses,
        cum_mass_threshold=cum_mass_threshold,
        ind_mass_threshold=ind_mass_threshold,
    )


def _numpy_vector(
    values: list[bool] | list[float] | list[int] | np.ndarray | torch.Tensor,
    *,
    dtype: type | None = None,
) -> np.ndarray:
    array = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
    return array.astype(dtype, copy=False) if dtype is not None else array


def _validated_fdr_weights(
    weights: list[float] | np.ndarray | torch.Tensor | None,
    length: int,
) -> np.ndarray:
    if weights is None:
        return np.ones(length, dtype=float)
    weight_array = _numpy_vector(weights, dtype=float)
    if weight_array.ndim != 1 or len(weight_array) != length:
        raise ValueError("weights must be one-dimensional and aligned with matches")
    if not np.all(np.isfinite(weight_array)) or np.any(weight_array < 0):
        raise ValueError("weights must contain finite, non-negative values")
    return weight_array


def _fdr_ranked_indices(
    confidence: np.ndarray,
    order: list[int] | np.ndarray | torch.Tensor | None,
) -> np.ndarray:
    if order is None:
        valid_indices = np.flatnonzero(~np.isnan(confidence))
        return valid_indices[np.argsort(-confidence[valid_indices], kind="stable")]

    order_array = _numpy_vector(order)
    if order_array.ndim != 1 or len(order_array) != len(confidence):
        raise ValueError("order must be one-dimensional and aligned with matches")
    if len(order_array) and order_array.dtype.kind not in "iu":
        raise ValueError("order must contain integer indices")
    order_array = order_array.astype(np.intp, copy=False)
    if len(order_array) and (
        np.any(order_array < 0)
        or np.any(order_array >= len(confidence))
        or np.any(np.bincount(order_array, minlength=len(confidence)) != 1)
    ):
        raise ValueError("order must be a permutation of every row")
    return order_array[~np.isnan(confidence[order_array])]


def recall_at_fdr(  # noqa: PLR0913 - ranking, weighting, and threshold inputs are independent
    matches: list[bool] | np.ndarray | torch.Tensor,
    confidence: list[float] | np.ndarray | torch.Tensor,
    *,
    fdr: float = 0.05,
    weights: list[float] | np.ndarray | torch.Tensor | None = None,
    denominator: float | None = None,
    order: list[int] | np.ndarray | torch.Tensor | None = None,
) -> tuple[float, float]:
    """Select maximal recall at an attainable, tie-complete FDR threshold.

    NaN confidence values are excluded only from the ranking. Their rows remain
    in the default recall denominator, as do all rows represented by a supplied
    denominator.

    Parameters
    ----------
    matches : list[bool], numpy.ndarray, or torch.Tensor
        Whether each prediction is peptide-correct.
    confidence : list[float], numpy.ndarray, or torch.Tensor
        Confidence used to rank predictions in descending order.
    fdr : float, default=0.05
        Maximum false-discovery rate, between zero and one.
    weights : list[float], numpy.ndarray, or torch.Tensor, optional
        Non-negative row weights, such as bootstrap multiplicities.
    denominator : float, optional
        Recall denominator. When omitted, the sum of all row weights is used,
        including weights for rows with NaN confidence.
    order : list[int], numpy.ndarray, or torch.Tensor, optional
        Precomputed descending-confidence permutation. Supplying it avoids
        repeatedly sorting a fixed ranking, such as across bootstrap draws.

    Returns
    -------
    recall : float
        Maximal recall at a complete confidence group satisfying ``fdr``.
    threshold : float
        Lowest confidence in the selected group, or ``1.0`` when no group
        qualifies.

    Raises
    ------
    ValueError
        If inputs are not one-dimensional and aligned, if ``order`` is not a
        permutation of every row, or if ``fdr``, weights, or the denominator
        are invalid.
    """
    match_array = _numpy_vector(matches)
    confidence_array = _numpy_vector(confidence, dtype=float)
    if match_array.ndim != 1 or confidence_array.ndim != 1:
        raise ValueError("matches and confidence must be one-dimensional")
    if len(match_array) != len(confidence_array):
        raise ValueError("matches and confidence must have the same length")
    if not 0 <= fdr <= 1:
        raise ValueError(f"fdr must be between 0 and 1, received {fdr}")

    weight_array = _validated_fdr_weights(weights, len(match_array))
    recall_denominator = float(weight_array.sum()) if denominator is None else float(denominator)
    if not np.isfinite(recall_denominator) or recall_denominator < 0:
        raise ValueError("denominator must be finite and non-negative")

    ranked_indices = _fdr_ranked_indices(confidence_array, order)
    if len(ranked_indices) == 0:
        return 0.0, 1.0

    ranked_confidence = confidence_array[ranked_indices]
    ranked_matches = match_array[ranked_indices].astype(bool, copy=False)
    ranked_weights = weight_array[ranked_indices]

    cumulative_weight = np.cumsum(ranked_weights)
    cumulative_matches = np.cumsum(ranked_weights * ranked_matches)
    group_ends = np.concatenate((ranked_confidence[1:] != ranked_confidence[:-1], [True]))
    precision = np.divide(
        cumulative_matches,
        cumulative_weight,
        out=np.zeros_like(cumulative_matches),
        where=cumulative_weight > 0,
    )
    eligible_group_ends = group_ends & (cumulative_weight > 0) & (precision >= 1 - fdr)
    eligible_indices = np.flatnonzero(eligible_group_ends)
    if len(eligible_indices) == 0:
        return 0.0, 1.0
    if recall_denominator == 0:
        raise ValueError("denominator must be positive when a confidence group qualifies")

    selected = eligible_indices[-1]
    return float(cumulative_matches[selected] / recall_denominator), float(ranked_confidence[selected])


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
        """Pad and stack sequences without truncating any emitted content.

        ``max_len`` is a minimum padding width, never a scoring length limit.
        Lists may contain individual sequences or batches.
        """

        def _width(tensor_like: torch.Tensor | list[torch.Tensor]) -> int:
            if isinstance(tensor_like, list):
                return max((item.shape[-1] for item in tensor_like), default=0)
            return tensor_like.shape[-1]

        length = max(self.max_len, _width(preds), _width(targets))

        def _prepare(tensor_like: torch.Tensor | list[torch.Tensor]) -> torch.Tensor:
            if isinstance(tensor_like, list):
                flattened: list[torch.Tensor] = []
                for item in tensor_like:
                    if item.dim() == 1:
                        flattened.append(item)
                    else:
                        flattened.extend(list(item.unbind(dim=0)))
                return cast("torch.Tensor", self.alphabet.pad_to_length(flattened, length))
            tensor = tensor_like
            if tensor.dim() == 1:
                tensor = tensor.unsqueeze(0)
            return cast("torch.Tensor", self.alphabet.pad_to_length(tensor, length))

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
    """Positional amino acid accuracy, averaged over peptide pairs.

    Special tokens and positions after the first ``EOS`` are removed and the remaining
    residues are left-aligned. Each pair with residues on both sides scores the fraction
    of target residues predicted at the same position.

    Validation logs this score as micro-averaged F1, precision, recall and accuracy.
    With padding targets ignored, every scored target position carries exactly one
    predicted label, so all four micro averages equal correct over target positions.

    Notes
    -----
    For distributed training, this metric uses 'sum' reduction to aggregate
    the sum and count of per-pair scores from all GPUs. The final metric is
    computed as total_sum / total_count, ensuring consistent results regardless
    of how samples are distributed across devices.
    """

    def __init__(self, alphabet: Alphabet) -> None:
        super().__init__(alphabet=alphabet)
        self.add_state("metric_sum", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("metric_count", default=torch.tensor(0), dist_reduce_fx="sum")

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

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ) -> None:
        """Update state with the positional accuracy of each peptide pair.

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
            If input tensors are empty.
        RuntimeError
            If a scored residue is outside the alphabet's token range.
        """
        preds, targets = self.pad_and_stack_sequences(preds, targets)

        if preds.numel() == 0 or targets.numel() == 0:
            raise ValueError("Input tensors cannot be empty")

        preds, pred_lengths = self._compact_tokens(preds)
        targets, target_lengths = self._compact_tokens(targets)
        include = (pred_lengths != 0) & (target_lengths != 0)
        preds, targets = preds[include], targets[include]
        num_classes = len(self.alphabet.tokens)
        if ((targets < 0) | (targets >= num_classes) | (preds < 0) | (preds >= num_classes)).any():
            raise RuntimeError(f"Expected amino acid class indices in [0, {num_classes})")
        correct = ((preds == targets) & (targets != self.alphabet.padding_idx)).sum(dim=1)
        self.metric_sum += (correct.float() / target_lengths[include].float()).sum()
        self.metric_count += include.sum()

    def compute(self) -> torch.Tensor:
        """Average the per-pair scores."""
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
        Minimum padding width; longer sequences are scored in full.
    """

    # Whether ``update`` or ``compute_unbatched`` accepts a precomputed ``alignment``.
    accepts_alignment: ClassVar[bool] = False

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
        self.mass_view = PeptideMassView(alphabet)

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
        target_lengths = np.empty(len(targets), dtype=np.int64)
        pred_lengths = np.empty(len(targets), dtype=np.int64)
        matched_residues = np.empty(len(targets), dtype=np.int64)
        for i, target in enumerate(targets):
            target_masses = self._token_masses(target)
            pred = preds[i]
            pred_masses = self._token_masses(pred.unsqueeze(0) if pred.ndim == 0 else pred)
            target_lengths[i] = len(target_masses)
            pred_lengths[i] = len(pred_masses)
            matched_residues[i] = self._novor_match(target_masses, pred_masses)
        return MassAlignment(target_lengths, pred_lengths, matched_residues)

    def cached_alignment(
        self,
        preds: torch.Tensor,
        targets: torch.Tensor,
        cache: dict[tuple[int, float, float], MassAlignment],
    ) -> MassAlignment:
        """Return this metric's alignment, reusing one computed for an equivalent metric.

        Batched updates score every position, whereas ``compute_unbatched`` truncates
        sequences to ``max_len``. Metrics that score the same number of positions with
        the same NOVOR tolerances share an alignment. Padding contributes no residue mass.

        Parameters
        ----------
        preds, targets : torch.Tensor
            Padded token batches for the same spectra.
        cache : dict of tuple to MassAlignment
            Alignments keyed by scored length and NOVOR tolerances, updated in place.

        Returns
        -------
        MassAlignment
            Counts over the positions this metric scores.
        """
        width = max(preds.size(1), targets.size(1))
        length = width if self.is_batchable else min(width, self.max_len)
        key = (length, self.cum_mass_threshold, self.ind_mass_threshold)
        if key not in cache:
            cache[key] = self.align(preds[:, :length], targets[:, :length])
        return cache[key]

    def aa_pep_matching(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        conf: torch.Tensor | np.ndarray | list[float] | None,
        threshold: float | None,
        *,
        alignment: MassAlignment | None = None,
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
            conf_i = conf[i]

            masses_targ = self.mass_view(targ.tolist())
            masses_pred = self.mass_view(pred.tolist())

            n_targ_aa += len(masses_targ)
            if conf_i >= threshold and len(masses_pred) > 0:
                n_pred_aa += len(masses_pred)
                n_pred_pep += 1

                n_match = self._novor_match(masses_targ, masses_pred)
                n_match_aa += n_match

                # Reuse the NOVOR alignment count already computed for AA recall.
                if len(masses_pred) == len(masses_targ) and n_match == len(masses_targ):
                    n_match_pep += 1

        return n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep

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
        if n_targ_aa == 0:
            raise ZeroDivisionError("Cannot compute precision-recall without any target amino acids")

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
        """Number of AA matches with NOVOR cumulative-mass alignment."""
        return mass_aa_match_count(
            masses_targ,
            masses_pred,
            cum_mass_threshold=self.cum_mass_threshold,
            ind_mass_threshold=self.ind_mass_threshold,
        )


class MassAUC(MassMetrics):
    accepts_alignment = True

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
        """Calculate peptide AUC, or NaN when no confidence-ranked predictions exist."""
        if conf is None:
            raise ValueError("Confidence vector is not provided")
        assert targs.dim() == 2
        assert preds.dim() == 2
        assert conf.dim() == 1
        assert targs.size(0) == preds.size(0)
        assert targs.shape[0] > 2, f"targs must have at least 2 samples, is instead: {targs.shape[0]}"
        x, y = self._get_pr_curve(targs, preds, conf)
        if not x:
            return float("nan")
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
            return recall_values, precision_values
        sample_positions = (n_samples * np.arange(N) / N).astype(int)
        sampled_idx = torch.cat((sorted_idx[sample_positions], sorted_idx[-1:])).cpu()

        if alignment is None:
            alignment = self.align(preds, targs)
        # Upcasting is exact, so cutoffs compare as before and NumPy accepts low-precision scores.
        scores = conf.detach().cpu().double()
        for threshold in scores[sampled_idx].tolist():
            _, _, recall, precision = self._compute_precision_recall(
                targs, preds, scores, threshold, alignment=alignment
            )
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
    """Peptide recall at a target false-discovery rate, ranked by confidence.

    The metric depends only on the *ordering* of the confidence vector, not its
    absolute scale, so confidence sources from different models (Casanovo score,
    InstaNovo log-probs, AlphaNovo confidence) are directly comparable.

    Confidence definition (review finding M1). AlphaNovo's confidence is not a
    single function — it depends on the decoding method, which the benchmark
    sets explicitly per model row (never via a silent default):

    - ``prediction_method=constrained`` (the headline ``AlphaNovo`` row,
      beam=10): geometric mean of token probabilities minus a precursor-mass
      penalty.
    - ``prediction_method=greedy`` (the ``AlphaNovo-default`` row, beam=1):
      arithmetic mean of token probabilities.

    These two definitions are not interchangeable, so the constrained and
    greedy AlphaNovo results are reported as distinct, separately-labelled rows
    rather than mixed into one leaderboard entry.
    """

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
        conf: torch.Tensor | np.ndarray | list[float],
        fdr: float = 0.05,
    ) -> tuple[float, float]:
        """Get model recall and confidence threshold at the specified FDR.

        NaN-confidence predictions (empty or unparseable outputs) are excluded
        from the ranked set used to compute precision, but they are counted in
        the recall denominator. This means an empty prediction is a miss: it
        lowers recall rather than being invisible.

        Parameters
        ----------
        targs : torch.Tensor or list[torch.Tensor]
            Ground-truth token sequences of shape (N, L) or a list of N tensors.
        preds : torch.Tensor or list[torch.Tensor]
            Predicted token sequences of shape (N, L) or a list of N tensors.
        conf : torch.Tensor, numpy.ndarray, or list[float]
            Per-prediction confidence scores. Use ``float("nan")`` for empty or
            unparseable predictions.
        fdr : float, default=0.05
            Target false-discovery rate. Recall is maximized over all complete
            confidence groups where precision is at least ``1 - fdr``.

        Returns
        -------
        recall : float
            Recall at the specified FDR, computed as (# correct at threshold) / N_total.
            N_total includes NaN-confidence predictions as misses.
        threshold : float
            Confidence threshold corresponding to the reported recall. Returns
            ``1.0`` when no threshold achieves the requested FDR.
        """
        matches = self._get_peptide_matches(targs, preds)
        return recall_at_fdr(matches, conf, fdr=fdr, denominator=len(matches))

    def _get_peptide_matches(
        self,
        targets: torch.Tensor,
        predictions: torch.Tensor,
    ) -> list[bool]:
        matches: list[bool] = []
        for i in range(targets.shape[0]):
            targ = targets[i]
            pred = predictions[i]

            masses_targ = self.mass_view(targ.tolist())
            masses_pred = self.mass_view(pred.tolist())

            matches.append(
                mass_peptide_match(
                    masses_targ,
                    masses_pred,
                    cum_mass_threshold=self.cum_mass_threshold,
                    ind_mass_threshold=self.ind_mass_threshold,
                )
            )
        return matches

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
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        recall, threshold = self.find_recall_at_fdr(targets, preds, conf, fdr=self.fdr)
        return {"recall": recall, "threshold": threshold}

    def reset(self) -> None:
        super().reset()


class MassPrecisionRecall(MassMetrics):
    """Peptide/AA precision and recall over every prediction.

    Confidence never filters these counts. A confidence gate would drop a
    low-scoring prediction from the numerator while leaving it in the
    denominator, which reads as a modelling result but is a scoring policy: only
    a model that emits negative confidence pays it, so the same number means
    different things for different models. Ranking by confidence belongs to the
    FDR and AUC curves, which sweep a threshold explicitly.
    """

    @property
    def conf_required(self) -> bool:
        # These counts ignore confidence entirely, so a competitor loader that
        # yields conf=None still reports the canonical unbatched pep_recall.
        # Only MassRecallAtFDR and MassAUC need a per-spectrum ranking.
        return False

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
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        aa_prec, aa_recall, pep_recall, pep_precision = self._compute_precision_recall(targets, preds)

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

    def __init__(self, alphabet: Alphabet, **kwargs) -> None:
        super().__init__(alphabet, **kwargs)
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
        n_targ_aa, n_pred_aa, n_match_aa, n_pred_pep, n_match_pep = self.aa_pep_matching(preds, targets, None, None)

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
