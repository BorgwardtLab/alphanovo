"""Sequence and chemical peptide metrics using the torchmetrics API.

Residue matching calls ``mass_metrics.mass_aa_match_count`` with separate
cumulative and individual mass tolerances. Terminal deltas fold into their
adjacent residues.

Chemical metrics accept explicit reference residue masses. Batchable metrics
reduce registered torchmetrics states across ranks. MassAUC, MassPrecisionRecall,
and MassRecallAtFDR consume the complete population through ``compute_masses``
or the token-based ``compute_unbatched`` interface.
"""

import bisect
import inspect
import warnings
from abc import ABC, abstractmethod
from collections import Counter
from typing import Any, cast

import jiwer
import numpy as np
import torch
import torchmetrics
from alphabase.constants.atom import MASS_ISOTOPE
from torchmetrics.functional.text import edit_distance

from alphanovo.tokenizers import Alphabet
from alphanovo.utils import mass_metrics
from alphanovo.utils.window_scoring import (
    compute_isotope_adjusted_precursor_bounds,
    validate_isolation_window_tensor,
)

# Set of metrics that cannot be processed in batches via the .update() method.
UNBATCHABLE_METRICS = ["MassAUC", "MassPrecisionRecall", "MassRecallAtFDR"]


class AbstractPeptideMetric(torchmetrics.Metric, ABC):
    """Base class for peptide metrics (can be peptide-level or AA-level metrics).

    Parameters
    ----------
    alphabet : Alphabet
        Mapping between peptide tokens and indices.
    max_len : int, default=100
        Expected maximum token sequence length for padding. The padding width
        expands to fit longer inputs, so sequences are never truncated.
    """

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
        """Pad sequences to a common width and stack them into batches.

        The common width is the maximum of ``self.max_len`` and all input sequence
        widths. No sequence is truncated. Lists may contain individual sequences
        or batches.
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
    """Average amino-acid token-set Jaccard similarity across peptide pairs.

    Each score is the intersection size divided by the union size, ignoring
    token order and multiplicity. Modified residues remain distinct tokens.

    Notes
    -----
    Score sums and peptide counts use sum reduction across distributed processes.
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
        """Accumulate token-set similarity for each predicted and target peptide pair."""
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
    """Compute amino-acid token recall, ignoring order and retaining multiplicity.

    For each peptide pair, sum the minimum predicted and target count of
    each token. Divide the total matches by the total target-token count.
    Modified residues remain distinct tokens; extra predicted tokens do not
    lower the score.

    Parameters
    ----------
    alphabet : Alphabet, optional
        Token mappings used to decode peptide sequences.

    Notes
    -----
    Match counts and target-token counts use sum reduction across distributed
    processes. An empty target population returns zero.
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
    """Base for peptide mass metrics, adapted from InstaNovo's ``Metrics`` [1]_.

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
        Threshold in Daltons for cumulative mass comparison in ``mass_aa_match_count``.
    ind_mass_threshold : float, default=0.1
        Threshold in Daltons for individual amino acid mass matching.
    max_len : int, default=100
        Expected maximum token sequence length for padding. The padding width
        expands to fit longer inputs, so sequences are never truncated.

    References
    ----------
    .. [1] InstaNovo, ``Metrics``.
       https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L12-L30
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

        Check the inputs selected by the metric's ``*_required`` flags, including
        calls that bypass the dataset collator. Required m/z and charge values must
        be finite and positive for mass and ppm calculations.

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

    def aa_pep_matching_masses(
        self,
        preds: list[list[float]],
        targets: list[list[float]],
        conf: torch.Tensor | np.ndarray | list[float] | None,
        threshold: float | None,
        *,
        alignment: MassAlignment | None = None,
    ) -> tuple[int, int, int, int, int]:
        """Count chemical matches independently of target token eligibility.

        Adapted from InstaNovo's matching counts [1]_ for explicit masses.

        Parameters
        ----------
        preds, targets : list[list[float]]
            Per-residue masses; unresolved emitted residues use NaN.
        conf : array-like | None
            Per-PSM confidence values.
        threshold : float | None
            Inclusive emission threshold; None includes every emitted prediction.

        Returns
        -------
        tuple[int, int, int, int, int]
            Reference residues, emitted residues, matched residues, emitted
            peptides, and matched peptides. Every reference contributes to recall.

        References
        ----------
        .. [1] InstaNovo, ``Metrics.compute_precision_recall``.
           https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L69-L127
        .. [2] Casanovo, ``aa_match_metrics``.
           https://github.com/Noble-Lab/casanovo/blob/c60e7ec64a00feeedca08b32960109b62ced7135/casanovo/denovo/evaluate.py#L253-L291
        """
        if conf is not None and threshold is not None:
            preds = [pred if score >= threshold else [] for pred, score in zip(preds, conf, strict=True)]
        counts = mass_metrics.mass_match_counts(
            targets,
            preds,
            cum_mass_threshold=self.cum_mass_threshold,
            ind_mass_threshold=self.ind_mass_threshold,
        )
        return (
            int(counts["aa_target"].sum()),
            int(counts["aa_predicted"].sum()),
            int(counts["aa_matched"].sum()),
            int(counts["pep_emitted"].sum()),
            int(counts["pep_matched"].sum()),
        )

    def precision_recall_masses(
        self,
        preds: list[list[float]],
        targets: list[list[float]],
        conf: torch.Tensor | None = None,
        threshold: float | None = None,
        *,
        alignment: MassAlignment | None = None,
    ) -> tuple[float, float, float, float]:
        """Compute chemical precision/recall from explicit residue masses.

        Parameters
        ----------
        preds, targets : list[list[float]]
            Prediction and reference residue masses for each spectrum.
        conf : torch.Tensor | None
            Prediction confidence values.
        threshold : float | None
            Inclusive confidence threshold.

        Returns
        -------
        tuple[float, float, float, float]
            Residue precision, residue recall, peptide recall, peptide precision.
        """
        aa_target, aa_predicted, aa_matched, pep_emitted, pep_matched = self.aa_pep_matching_masses(
            preds, targets, conf, threshold
        )
        values = mass_metrics.precision_recall_from_counts(
            aa_target=aa_target,
            aa_predicted=aa_predicted,
            aa_matched=aa_matched,
            pep_target=len(targets),
            pep_emitted=pep_emitted,
            pep_matched=pep_matched,
        )
        return values["aa_prec"], values["aa_recall"], values["pep_recall"], values["pep_precision"]

    def _mass_aa_match_count(
        self,
        masses_targ: list[float],
        masses_pred: list[float],
    ) -> int:
        """Count aligned residues using the configured mass tolerances."""
        return mass_metrics.mass_aa_match_count(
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
        return self.compute_masses(
            self.alphabet.get_residue_masses(preds), self.alphabet.get_residue_masses(targets), conf
        )

    def compute_masses(self, preds: list[list[float]], targets: list[list[float]], conf: torch.Tensor) -> float:
        """Integrate the existing sampled PR curve over complete chemical references.

        Adapted from InstaNovo's ``Metrics.calc_auc`` and ``_get_pr_curve`` [1]_.

        Parameters
        ----------
        preds, targets : list[list[float]]
            Prediction and reference residue masses for every PSM.
        conf : torch.Tensor
            Per-PSM confidence values.

        Returns
        -------
        float
            Area under the sampled peptide precision/recall curve.

        References
        ----------
        .. [1] InstaNovo, ``Metrics.calc_auc`` and ``Metrics._get_pr_curve``.
           https://github.com/instadeepai/InstaNovo/blob/55a9a3ff7c18e2748c0ef7fc6ba3213002ad6a0f/instanovo/utils/metrics.py#L129-L195
        """
        scores = conf.detach().cpu().numpy()
        if not np.isfinite(scores).any():
            return float("nan")
        emitted = np.array([bool(row) for row in preds]) & np.isfinite(scores)
        ordered = np.flatnonzero(emitted)[np.argsort(scores[emitted])]
        if not len(ordered):
            return 0.0
        sampled = [*ordered[(len(ordered) * np.arange(20) / 20).astype(int)], ordered[-1]]
        values = [self.precision_recall_masses(preds, targets, conf, float(scores[idx])) for idx in sampled]
        recall = np.array([v[2] for v in values])[::-1]
        precision = np.array([v[3] for v in values])[::-1]
        return float(np.sum(np.diff(recall) * (precision[1:] + precision[:-1]) / 2))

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
        matches: list[bool] = []
        for i in range(targets.shape[0]):
            targ = targets[i]
            pred = predictions[i]

            masses_targ = self.alphabet.get_residue_masses([targ])[0]
            masses_pred = self.alphabet.get_residue_masses([pred])[0]

            if len(masses_pred) == 0 or len(masses_targ) == 0:
                matches.append(False)
                continue

            n_match = self._mass_aa_match_count(masses_targ, masses_pred)
            matches.append(len(masses_pred) == len(masses_targ) and len(masses_targ) == n_match)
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

    def compute_unbatched(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        targets: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None,
        prec_charge: torch.Tensor | None,
        conf: torch.Tensor | None,
    ) -> dict[str, float]:
        preds, targets = self.pad_and_stack_sequences(preds, targets)
        return self.compute_masses(
            self.alphabet.get_residue_masses(preds), self.alphabet.get_residue_masses(targets), conf
        )

    def compute_masses(
        self, preds: list[list[float]], targets: list[list[float]], conf: torch.Tensor
    ) -> dict[str, float]:
        """Compute recall at FDR with all references and emitted-only precision.

        Parameters
        ----------
        preds, targets : list[list[float]]
            Prediction and reference residue masses for every PSM, including abstentions.
        conf : torch.Tensor
            Prediction confidence values.

        Returns
        -------
        dict[str, float]
            Recall and confidence threshold at the configured FDR.
        """
        scores = conf.detach().cpu().numpy()
        emitted = np.array([bool(row) for row in preds]) & np.isfinite(scores)
        order = np.flatnonzero(emitted)[np.argsort(scores[emitted])[::-1]]
        matches = np.array(
            [
                bool(pred) and len(pred) == len(targ) == self._mass_aa_match_count(targ, pred)
                for pred, targ in zip(preds, targets, strict=True)
            ]
        )
        csum = np.cumsum(matches[order])
        precision = csum / (np.arange(len(order)) + 1)
        if all(precision < (1 - self.fdr)):
            return {"recall": 0.0, "threshold": 1.0}
        idx = len(precision) - bisect.bisect_right(precision[::-1], 1 - self.fdr) - 1
        return {"recall": float(csum[idx] / len(targets)), "threshold": float(scores[order[idx]])}

    def reset(self) -> None:
        super().reset()


class MassPrecisionRecall(MassMetrics):
    """Token adapter for shared residue-mass peptide/AA precision and recall.

    Notes
    -----
    This unbatched metric consumes the complete population. Use
    ``MassPrecisionRecallBatched`` for distributed sum reduction, or
    ``alphanovo.utils.mass_metrics.mass_precision_recall`` to score masses
    without constructing an alphabet.
    """

    @property
    def conf_required(self) -> bool:
        # These counts ignore confidence entirely, so a competitor loader that
        # yields conf=None still reports the canonical unbatched pep_recall.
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
        return self.compute_masses(
            self.alphabet.get_residue_masses(preds), self.alphabet.get_residue_masses(targets), conf
        )

    def compute_masses(
        self, preds: list[list[float]], targets: list[list[float]], conf: torch.Tensor | None = None
    ) -> dict[str, float]:
        """Score explicit residue masses independently of confidence.

        Parameters
        ----------
        preds, targets : list[list[float]]
            Complete prediction and reference residue masses, including
            masses outside the alphabet. Terminal modifications are folded
            into adjacent residues; unresolved emitted residues use NaN.
        conf : torch.Tensor | None
            Accepted for the metric interface; precision/recall counts every emission.

        Returns
        -------
        dict[str, float]
            Residue/peptide precision and recall.
        """
        return mass_metrics.mass_precision_recall(
            targets,
            preds,
            cum_mass_threshold=self.cum_mass_threshold,
            ind_mass_threshold=self.ind_mass_threshold,
        )

    def reset(self) -> None:
        super().reset()


class MassPrecisionRecallBatched(MassMetrics):
    """Accumulate shared mass precision/recall counts across batches and ranks.

    Notes
    -----
    All six counts are registered TorchMetrics states with sum reduction.
    Updates retain the metric device; distributed compute reduces counts
    before calculating ratios. Token inputs use ``Alphabet.get_residue_masses``;
    explicit masses use the same core without vocabulary checks.
    """

    n_targ_aa: torch.Tensor
    n_pred_aa: torch.Tensor
    n_match_aa: torch.Tensor
    n_pred_pep: torch.Tensor
    n_match_pep: torch.Tensor
    n_targ_pep: torch.Tensor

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
        self._update_masses(self.alphabet.get_residue_masses(preds), self.alphabet.get_residue_masses(targets))

    def update_masses(
        self, preds: list[list[float]], targets: list[list[float]], *, conf: torch.Tensor | None = None
    ) -> None:
        """Accumulate explicit chemical matches; sum states synchronize across ranks.

        Parameters
        ----------
        preds, targets : list[list[float]]
            Per-residue prediction and reference masses, with every PSM retained.
            Terminal modifications are folded into adjacent residues. Known
            masses outside the alphabet are scored directly; emitted NaNs
            retain their precision denominators.
        conf : torch.Tensor | None
            Accepted for the metric interface; precision/recall counts every emission.
        """
        # Direct mass updates need the same cache invalidation as token updates.
        self._wrap_update(self._update_masses)(preds, targets)

    def _update_masses(self, preds: list[list[float]], targets: list[list[float]]) -> None:
        counts = mass_metrics.mass_match_counts(
            targets,
            preds,
            cum_mass_threshold=self.cum_mass_threshold,
            ind_mass_threshold=self.ind_mass_threshold,
        )
        self.n_targ_aa += int(counts["aa_target"].sum())
        self.n_pred_aa += int(counts["aa_predicted"].sum())
        self.n_match_aa += int(counts["aa_matched"].sum())
        self.n_pred_pep += int(counts["pep_emitted"].sum())
        self.n_match_pep += int(counts["pep_matched"].sum())
        self.n_targ_pep += int(counts["pep_target"].sum())

    def compute(self) -> dict[str, torch.Tensor]:
        """Reduce synchronized counts to residue and peptide precision/recall.

        Returns
        -------
        dict[str, torch.Tensor]
            ``aa_prec``, ``aa_recall``, ``pep_recall`` and ``pep_precision``
            on the metric device, with unit precision for no emissions and
            NaN recall for empty reference denominators.
        """
        return mass_metrics.precision_recall_from_counts(
            aa_target=self.n_targ_aa,
            aa_predicted=self.n_pred_aa,
            aa_matched=self.n_match_aa,
            pep_target=self.n_targ_pep,
            pep_emitted=self.n_pred_pep,
            pep_matched=self.n_match_pep,
        )

    def reset(self) -> None:
        """Reset counts and cached results, retaining the metric device."""
        # The abstract peptide bases have no-op reset hooks.
        torchmetrics.Metric.reset(self)


class MassMatchesPrecursor(MassMetrics):
    """Accumulate precursor matches and isotope-adjusted mass errors.

    Notes
    -----
    Precursor m/z uses the alphabet's token arithmetic with integer charges.
    Ppm comparisons use float64 before errors are converted to the default
    floating dtype. Registered states stay on the metric device and use sum
    reduction across distributed processes.
    """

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
        """Check one peptide using the shared batch precursor calculation.

        Parameters
        ----------
        seq : torch.Tensor
            One-dimensional peptide token sequence. Tokens after the first EOS
            are ignored.
        prec_mz : float
            Measured precursor m/z.
        prec_charge : int
            Precursor charge.

        Returns
        -------
        tuple[bool, list[float]]
            Whether any isotope error is strictly below the matching tolerance,
            followed by absolute float64 ppm errors. Empty sequences return
            false and infinite errors.
        """
        assert isinstance(seq, torch.Tensor)
        assert seq.dim() == 1
        errors_ppm = self._precursor_errors_ppm(
            seq.unsqueeze(0),
            torch.tensor([prec_mz], device=seq.device, dtype=torch.float64),
            torch.tensor([prec_charge], device=seq.device, dtype=torch.float64),
        )[0]
        return bool((errors_ppm < self.match_tolerance).any()), errors_ppm.tolist()

    def batched_matches_precursor(
        self,
        tokenized_sequences: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Match a peptide batch without transferring results off its device.

        Parameters
        ----------
        tokenized_sequences : torch.Tensor
            Token sequences of shape ``(batch, sequence_length)``.
        prec_mz, prec_charge : torch.Tensor
            Measured m/z and charge for every peptide, each of shape ``(batch,)``.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            Boolean matches of shape ``(batch,)`` and absolute ppm errors of
            shape ``(batch, isotope_count)``, both on the token device. Errors
            use the default floating dtype; matching uses their float64 values.
        """
        errors_ppm = self._precursor_errors_ppm(tokenized_sequences, prec_mz, prec_charge)
        return (errors_ppm < self.match_tolerance).any(dim=1), errors_ppm.to(torch.get_default_dtype())

    def _precursor_errors_ppm(
        self,
        tokenized_sequences: torch.Tensor,
        prec_mz: torch.Tensor,
        prec_charge: torch.Tensor,
    ) -> torch.Tensor:
        """Calculate absolute ppm errors with the scalar operation order."""
        assert tokenized_sequences.ndim == 2
        assert prec_mz.shape == prec_charge.shape == tokenized_sequences.shape[:1]
        isotope_min, isotope_max = self.isotope_error_range
        isotope_count = len(range(isotope_min, isotope_max + 1))
        if tokenized_sequences.shape[1] == 0:
            return torch.full(
                (tokenized_sequences.shape[0], isotope_count),
                float("inf"),
                device=tokenized_sequences.device,
                dtype=torch.float64,
            )
        charges = prec_charge.to(device=tokenized_sequences.device)
        mz_theoretical = self.alphabet.calc_mass_batch_from_tokens(tokenized_sequences, charges.long()).double()
        mz_measured = prec_mz.to(device=tokenized_sequences.device, dtype=torch.float64)
        isotopes = torch.arange(isotope_count, device=tokenized_sequences.device, dtype=torch.float64) + isotope_min
        errors_ppm = (
            (
                mz_theoretical[:, None]
                - (mz_measured[:, None] - isotopes[None, :] * MASS_ISOTOPE / charges.double()[:, None])
            )
            / mz_measured[:, None]
            * 10**6
        )
        return errors_ppm.abs()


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
    max_len : int, default=100
        Expected maximum token sequence length for padding. The padding width
        expands to fit longer inputs, so sequences are never truncated.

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
        resolved = torch.tensor(
            [bool(row) and np.isfinite(row).all() for row in self.alphabet.get_residue_masses(preds)],
            device=preds.device,
        )
        matched &= resolved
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
    """Average amino-acid edit error rates after mapping mass-equivalent tokens.

    For each peptide, divide substitutions, deletions, and insertions by the
    reference length using Jiwer. Mass-equivalent tokens, such as I and L,
    share a representation. The rate is zero for a perfect match and can
    exceed one when insertions outnumber reference residues.

    Parameters
    ----------
    alphabet : Alphabet
        Token mappings and mass equivalences.
    **kwargs
        Additional arguments passed to the base metric.

    Notes
    -----
    Per-peptide error sums and peptide counts use sum reduction across
    distributed processes. The result is a mean of peptide error rates.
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
        """Compute the edit error rate for one mass-equivalent peptide pair.

        Parameters
        ----------
        peptides_truth : torch.Tensor
            One-dimensional reference token sequence.
        peptides_predicted : torch.Tensor
            One-dimensional predicted token sequence.

        Returns
        -------
        float
            Edit error rate; zero for a perfect match and possibly greater than one.

        Raises
        ------
        TypeError
            If either input is not a tensor.
        ValueError
            If either tensor is not one-dimensional.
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
