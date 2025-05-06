# -*- coding: utf-8 -*-
"""metrics.py: Metrics for evaluating peptide sequence predictions."""

import bisect
import warnings
from abc import ABC, abstractmethod
from collections import Counter

import jiwer
import numpy as np
import torch
import torchmetrics

from alphapeptseq.tokenizers import Alphabet

CARBON_MASS_DELTA = 1.00335


class AbstractPeptideMetric(torchmetrics.Metric, ABC):
    """Base class for peptide metrics (can be peptide-level or AA-level metrics)."""

    def __init__(
        self,
        alphabet: Alphabet,
    ):
        super().__init__()
        self.alphabet = alphabet

    @property
    @abstractmethod
    def conf_required(self): ...

    @property
    @abstractmethod
    def prec_mz_required(self): ...

    @property
    @abstractmethod
    def prec_charge_required(self): ...

    @abstractmethod
    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
        pass

    @abstractmethod
    def compute(self):
        pass

    @abstractmethod
    def reset(self):
        pass


class PeptideRecovery(AbstractPeptideMetric):
    """Metric for calculating the recovery of peptide sequences.

    This class compares predicted and target sequences to determine
    the proportion of exact matches across a specified dimension.
    """

    def __init__(
        self,
        dim: int = 1,
        alphabet: Alphabet = None,
    ):
        super().__init__(alphabet=alphabet)
        self.dim = dim
        self.add_state(
            "matches", default=torch.tensor([]), dist_reduce_fx="cat"
        )

    @property
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
        pred_strings, target_strings = (
            self.alphabet.decode(
                preds, to_single_char=True, remove_special_tokens=True
            ),
            self.alphabet.decode(
                target, to_single_char=True, remove_special_tokens=True
            ),
        )
        sequence_match = torch.tensor(
            [
                pred_str == target_str
                for pred_str, target_str in zip(pred_strings, target_strings)
            ]
        )
        self.matches = torch.cat([self.matches, sequence_match])

    def compute(self):
        """
        Compute the final performance metric.

        Returns
        -------
            torch.Tensor: The final performance metric.
        """
        assert len(self.matches) > 0, "Matches tensor is empty"
        return (self.matches.sum() / len(self.matches)).item()

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.matches = torch.tensor([])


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
    """

    def __init__(
        self,
        substitution_cost: int = 1,
        alphabet: Alphabet = None,
    ):
        """
        Initialize the Levenshtein distance metric.

        Parameters
        ----------
        substitution_cost : int, optional
            The cost of substituting one character for another in the Levenshtein
                distance calculation.
            Default is 1.0.
        alphabet : Alphabet, optional
            The Alphabet object containing the mapping between tokens and indices.
            This is used to convert the predicted and target indices back to characters
            for string comparison.
        """
        super().__init__(alphabet=alphabet)
        self.edit_distance = torchmetrics.text.EditDistance(
            substitution_cost=substitution_cost
        )
        # Add states from EditDistance metric
        self.add_state(
            "distances", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    @property
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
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
        pred_strings, target_strings = (
            self.alphabet.decode(
                preds, to_single_char=True, remove_special_tokens=True
            ),
            self.alphabet.decode(
                target, to_single_char=True, remove_special_tokens=True
            ),
        )

        self.edit_distance.update(pred_strings, target_strings)

    def compute(self):
        """Compute the final performance metric."""
        return self.edit_distance.compute()

    def reset(self):
        """Reset the state of the metric."""
        self.edit_distance.reset()
        super().reset()
        self.distances = torch.tensor(0.0)
        self.total = torch.tensor(0.0)


class PeptideJaccard(AbstractPeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences.

    Notes
    -----
    Often it's easier to predict the type of AAs predicted but harder to predict
    the order of the (modified) AAs.

    TODO: normalize by the cardiality of the set for each peptide?
    """

    def __init__(
        self,
        alphabet: Alphabet = None,
        eps: float = 1e-10,
    ):
        super().__init__(alphabet=alphabet)
        self.add_state(
            "jaccard", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.eps = eps

    @property
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
        """Update the state with the predicted and target sequences.

        TODO:
        - Maybe circumvent the need to convert to strings by using the tokens
            directly?
        """
        pred_strings, target_strings = (
            self.alphabet.decode(
                preds, to_single_char=True, remove_special_tokens=True
            ),
            self.alphabet.decode(
                target, to_single_char=True, remove_special_tokens=True
            ),
        )
        for pred_string, target_string in zip(pred_strings, target_strings):
            unique_target_chars = set(target_string)
            unique_pred_chars = set(pred_string)
            self.jaccard += len(unique_pred_chars & unique_target_chars) / (
                len(unique_target_chars) + self.eps
            )
            self.total += 1

    def compute(self):
        """Compute the final performance metric."""
        return (
            self.jaccard / self.total if self.total > 0 else torch.tensor(0.0)
        )

    def reset(self):
        """Reset the state of the metric."""
        self.jaccard = torch.tensor(0.0)
        self.total = torch.tensor(0.0)


class PeptideJaccardCount(AbstractPeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences.
    TODO: normalize by the cardiality or GT count of the set for each peptide?
    """

    def __init__(self, alphabet: Alphabet = None):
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
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def update(
        self,
        preds: torch.Tensor,
        target: torch.Tensor,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
        """Update the state with the predicted and target sequences."""
        pred_strings, target_strings = (
            self.alphabet.decode(
                preds, to_single_char=True, remove_special_tokens=True
            ),
            self.alphabet.decode(
                target, to_single_char=True, remove_special_tokens=True
            ),
        )
        for pred_string, target_string in zip(pred_strings, target_strings):
            pred_counts = Counter(pred_string)
            target_counts = Counter(target_string)
            self.value_count_matches += sum(
                list((pred_counts & target_counts).values())
            )
            self.total_target_counts += sum(list(target_counts.values()))

    def compute(self):
        """Compute the final performance metric."""
        return (
            self.value_count_matches / self.total_target_counts
            if self.total_target_counts > 0
            else torch.tensor(0.0)
        )

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.value_count_matches = torch.tensor(0.0)
        self.total_target_counts = torch.tensor(0.0)


class AminoAcidMetric(AbstractPeptideMetric):
    """Wrapper class for amino acid level torchmetrics that removes special tokens before computing metrics."""

    def __init__(
        self,
        metric_class,
        alphabet: Alphabet,
        **metric_kwargs,
    ):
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
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def _compute_sequence_metric(self, pred, tgt):
        """Compute metric for a single sequence pair after masking padding tokens.

        Args:
            pred: Predicted sequence tensor
            tgt: Target sequence tensor

        Returns:
            torch.Tensor: Computed metric value, or 0.0 if either sequence is empty

        Raises:
            ValueError: If either sequence is empty
        """
        if pred.numel() == 0 or tgt.numel() == 0:
            raise ValueError("Empty sequences")

        self.metric = self.metric.cpu()
        return self.metric(pred, tgt)

    def update(
        self,
        preds: torch.Tensor | list[torch.Tensor],
        target: torch.Tensor | list[torch.Tensor],
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
        """Update state after removing special tokens.

        Args:
            preds: Predicted sequence tensor
            target: Target sequence tensor

        Returns:
            None

        Raises:
            ValueError: If input tensors are empty or invalid
        """
        if preds.numel() == 0 or target.numel() == 0:
            raise ValueError("Input tensors cannot be empty")

        clean_preds = self.alphabet.remove_special_tokens(preds)
        clean_target = self.alphabet.remove_special_tokens(target)

        max_len_preds = max([pred.shape[0] for pred in clean_preds])
        max_len_target = max([tgt.shape[0] for tgt in clean_target])
        max_len = max(max_len_preds, max_len_target)

        clean_preds = self.alphabet.pad_to_length(clean_preds, max_len)
        clean_target = self.alphabet.pad_to_length(clean_target, max_len)

        # Calculate metric for each pair
        metric_values = []
        for pred, tgt in zip(clean_preds, clean_target):
            if pred.numel() == 0 or tgt.numel() == 0:
                raise ValueError("Skipping sequence pair due to empty tensors")

            metric_value = self._compute_sequence_metric(pred, tgt)
            if not torch.isnan(metric_value) and not torch.isinf(metric_value):
                metric_values.append(metric_value)
            else:
                raise ValueError(
                    "Invalid metric value - skipping sequence pair"
                )

        if not metric_values:
            raise ValueError("No valid metric values computed - skipping batch")

        metric_values_tensor = torch.stack(metric_values)
        self.sequence_metrics = torch.cat(
            [self.sequence_metrics, metric_values_tensor]
        )

    def compute(self):
        """Compute the wrapped metric."""
        return self.sequence_metrics.mean()

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.sequence_metrics = torch.tensor([])


class MassMetrics(AbstractPeptideMetric):
    """Peptide metrics class. Adapted from InstaNovo."""

    # TODO: What's isotope_error_range?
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
        self.add_state("truths", default=torch.tensor([]), dist_reduce_fx="cat")
        self.add_state("preds", default=torch.tensor([]), dist_reduce_fx="cat")

        if self.prec_mz_required:
            self.add_state(
                "prec_mz", default=torch.tensor([]), dist_reduce_fx="cat"
            )
        if self.prec_charge_required:
            self.add_state(
                "prec_charge", default=torch.tensor([]), dist_reduce_fx="cat"
            )
        if self.conf_required:
            self.add_state(
                "conf", default=torch.tensor([]), dist_reduce_fx="cat"
            )

    def pad_sequences(self, truths, preds):
        truths = torch.nn.functional.pad(
            truths,
            (0, self.max_len - truths.shape[1]),
            value=self.alphabet.padding_idx,
        )
        preds = torch.nn.functional.pad(
            preds,
            (0, self.max_len - preds.shape[1]),
            value=self.alphabet.padding_idx,
        )
        return truths, preds

    def update(
        self,
        truths,
        preds,
        prec_mz: torch.Tensor | None = None,
        prec_charge: torch.Tensor | None = None,
        conf: torch.Tensor | None = None,
    ):
        truths, preds = self.pad_sequences(truths, preds)
        self.truths = torch.cat([self.truths, truths.cpu()])
        self.preds = torch.cat([self.preds, preds.cpu()])
        if self.prec_mz_required:
            self.prec_mz = torch.cat([self.prec_mz, prec_mz.cpu()])
        if self.prec_charge_required:
            self.prec_charge = torch.cat([self.prec_charge, prec_charge.cpu()])
        if self.conf_required:
            self.conf = torch.cat([self.conf, conf.cpu()])

    def reset(self):
        self.truths = torch.tensor([])
        self.preds = torch.tensor([])
        if self.prec_mz_required:
            self.prec_mz = torch.tensor([])
        if self.prec_charge_required:
            self.prec_charge = torch.tensor([])
        if self.conf_required:
            self.conf = torch.tensor([])
        super().reset()

    # Adapted from https://github.com/Noble-Lab/casanovo/blob/main/casanovo/denovo/evaluate.py
    def _compute_precision_recall(
        self,
        targets: list[str] | list[list[str]],
        predictions: list[str] | list[list[str]],
        confidence: list[float] | None = None,
        threshold: float | None = None,
    ) -> tuple[float, float, float, float]:
        """Calculate precision and recall at peptide- and AA-level.

        Args:
            targets: Target peptides.
            predictions: Model predicted peptides.
            confidence: Optional model confidence.
            threshold: Optional confidence threshold.
        """
        n_targ_aa, n_pred_aa, n_match_aa = 0, 0, 0
        n_pred_pep, n_match_pep = 0, 0

        if confidence is None or threshold is None:
            threshold = 0
            confidence = np.ones(len(predictions))  # type: ignore

        for i in range(len(targets)):
            targ = targets[i]
            pred = (
                predictions[i].unsqueeze(0)
                if predictions[i].dim() == 0
                else predictions[i]
            )
            conf = confidence[i]  # type: ignore

            # Legacy for old regex, may be removed
            if len(pred) > 0 and pred[0] == "":
                pred = []

            n_targ_aa += len(targ)
            if conf >= threshold and len(pred) > 0:
                n_pred_aa += len(pred)
                n_pred_pep += 1

                n_match = self._novor_match(targ, pred)
                n_match_aa += n_match

                if len(pred) == len(targ) and len(targ) == n_match:
                    n_match_pep += 1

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
        a: list[str],
        b: list[str],
    ) -> int:
        """Number of AA matches with novor method."""
        n = 0
        mass_a: list[float] = [self.alphabet.idx_to_mass[x.item()] for x in a]
        mass_b: list[float] = [self.alphabet.idx_to_mass[x.item()] for x in b]
        cum_mass_a = np.cumsum(mass_a)
        cum_mass_b = np.cumsum(mass_b)

        i, j = 0, 0
        while i < len(a) and j < len(b):
            if abs(cum_mass_a[i] - cum_mass_b[j]) < self.cum_mass_threshold:
                n += int(abs(mass_a[i] - mass_b[j]) < self.ind_mass_threshold)
                i += 1
                j += 1
            elif cum_mass_b[j] > cum_mass_a[i]:
                i += 1
            else:
                j += 1
        return n


class MassAUC(MassMetrics):
    def __init__(self, alphabet: Alphabet, **kwargs):
        super().__init__(alphabet, **kwargs)

    @property
    def conf_required(self):
        return True

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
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
        assert (
            targs.shape[0] > 2
        ), f"targs must have at least 2 samples, is instead: {targs.shape[0]}"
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
        x, y = [], []
        t_idx = np.argsort(np.array(conf))
        t_idx = t_idx[~conf[t_idx].isnan()]
        t_idx = list(t_idx[(t_idx.shape[0] * np.arange(N) / N).astype(int)]) + [
            t_idx[-1]
        ]
        for t in conf[t_idx]:  # type: ignore
            _, _, recall, precision = self._compute_precision_recall(
                targs, preds, conf, t
            )
            x.append(recall)
            y.append(precision)
        return x, y

    def compute(self):
        auc = self.calc_auc(self.truths, self.preds, self.conf)
        return auc

    def reset(self):
        super().reset()
        self.truths = torch.tensor([])
        self.preds = torch.tensor([])
        self.conf = torch.tensor([])


class MassRecallAtFDR(MassMetrics):
    def __init__(self, alphabet: Alphabet, fdr: float = 0.05, **kwargs):
        super().__init__(alphabet, **kwargs)
        self.fdr = fdr

    @property
    def conf_required(self):
        return True

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def compute(self):
        recall, threshold = self.find_recall_at_fdr(
            self.truths, self.preds, self.conf, fdr=self.fdr
        )
        return {"recall": recall, "threshold": threshold}

    def find_recall_at_fdr(
        self,
        targs: list[str] | list[list[str]],
        preds: list[str] | list[list[str]],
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
            if len(pred) > 0 and pred[0] == "":
                pred = []
            n_match = self._novor_match(targ, pred)
            matches.append(len(pred) == len(targ) and len(targ) == n_match)
        return matches


class MassPrecisionRecall(MassMetrics):
    def __init__(self, alphabet: Alphabet, threshold: float = 0, **kwargs):
        super().__init__(alphabet, **kwargs)
        self.threshold = threshold

    @property
    def conf_required(self):
        return True

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def compute(self):
        # TODO: self.compute_precision_recall has to be in the parent class bc it's used in mutliple classes.

        aa_prec, aa_recall, pep_recall, pep_precision = (
            self._compute_precision_recall(
                self.truths, self.preds, self.conf, self.threshold
            )
        )
        return {
            "aa_prec": aa_prec,
            "aa_recall": aa_recall,
            "pep_recall": pep_recall,
            "pep_precision": pep_precision,
        }


class MassMatchesPrecursor(MassMetrics):
    def __init__(self, alphabet: Alphabet, **kwargs):
        super().__init__(alphabet, **kwargs)

    @property
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return True

    @property
    def prec_charge_required(self):
        return True

    def compute(self):
        matches_truth, delta_mass_ppm_truth = self.batched_matches_precursor(
            self.truths, self.prec_mz, self.prec_charge
        )
        matches_preds, delta_mass_ppm_preds = self.batched_matches_precursor(
            self.preds, self.prec_mz, self.prec_charge
        )
        # TODO: return a dict.
        return {
            "matches_truth": matches_truth.float().mean(),
            "delta_mass_ppm_truth": delta_mass_ppm_truth.float().mean(),
            "matches_preds": matches_preds.float().mean(),
            "delta_mass_ppm_preds": delta_mass_ppm_preds.float().mean(),
            "delta_mass_ppm_truth_std": delta_mass_ppm_truth.float().std(),
            "delta_mass_ppm_preds_std": delta_mass_ppm_preds.float().std(),
            "delta_mass_ppm_truth_median": delta_mass_ppm_truth.float().median(),
            "delta_mass_ppm_preds_median": delta_mass_ppm_preds.float().median(),
        }

    def matches_precursor(
        self,
        seq: str | list[str],
        prec_mz: float,
        prec_charge: int,
        prec_tol: float = 50,
    ) -> tuple[bool, list[float]]:
        """Check if a sequence matches the precursor mass within some tolerance."""
        assert isinstance(seq, torch.Tensor)
        assert seq.dim() == 1
        assert seq.size(0) > 0
        if seq is torch.empty(0):
            return False, []

        seq_mz = self._mass(seq, charge=prec_charge)
        delta_mass_ppm = [
            self._calc_mass_error(seq_mz, prec_mz, prec_charge, isotope)
            for isotope in range(
                self.isotope_error_range[0],
                self.isotope_error_range[1] + 1,
            )
        ]
        return any(abs(d) < prec_tol for d in delta_mass_ppm), delta_mass_ppm

    def batched_matches_precursor(
        self, tokenized_sequences, prec_mz, prec_charge
    ):
        matches = []
        delta_mass_ppm = []
        for i in range(tokenized_sequences.shape[0]):
            tokens = tokenized_sequences[i]
            matches_seq, delta_mass_ppm_seq = self.matches_precursor(
                tokens,
                prec_mz[i],
                prec_charge[i],
            )
            matches.append(matches_seq)
            delta_mass_ppm.append(delta_mass_ppm_seq)
        return torch.tensor(matches), torch.tensor(delta_mass_ppm)

    def _mass(self, seq: str | list[str], charge: int | None = None) -> float:
        """Calculate a peptide's mass or m/z."""
        return self.alphabet.get_sequence_mass(seq, charge)  # type: ignore

    def _calc_mass_error(
        self,
        mz_theoretical: float,
        mz_measured: float,
        charge: int,
        isotope: int = 0,
    ) -> float:
        """Calculate the mass error between theoretical and actual mz in ppm."""
        return float(
            (
                mz_theoretical
                - (mz_measured - isotope * CARBON_MASS_DELTA / charge)
            )
            / mz_measured
            * 10**6
        )


class MassER(MassMetrics):
    def __init__(self, alphabet: Alphabet, **kwargs):
        super().__init__(alphabet, **kwargs)

    @property
    def conf_required(self):
        return False

    @property
    def prec_mz_required(self):
        return False

    @property
    def prec_charge_required(self):
        return False

    def compute(self):
        return self.batched_aa_er(self.truths, self.preds).mean()

    def batched_aa_er(self, tokenized_truth, tokenized_preds):
        er = []
        for i in range(tokenized_truth.shape[0]):
            er.append(
                self.compute_aa_er(tokenized_truth[i], tokenized_preds[i])
            )
        return torch.tensor(er)

    def compute_aa_er(
        self,
        peptides_truth: torch.Tensor,
        peptides_predicted: torch.Tensor,
    ) -> float:
        """Compute amino-acid level error-rate."""
        assert isinstance(
            peptides_truth, torch.Tensor
        ), f"peptides_truth must be a tensor, is instead: {peptides_truth}"
        assert isinstance(
            peptides_predicted, torch.Tensor
        ), f"peptides_predicted must be a tensor, is instead: {peptides_predicted}"
        assert (
            peptides_truth.dim() == 1
        ), f"peptides_truth must be a 1D tensor, is instead: {peptides_truth.dim()}"
        assert (
            peptides_predicted.dim() == 1
        ), f"peptides_predicted must be a 1D tensor, is instead: {peptides_predicted.dim()}"
        if peptides_truth.numel() == 0:
            warnings.warnings(
                f"compute_aa_er: empty truth tensor: {peptides_truth}"
            )
        if peptides_predicted.numel() == 0:
            warnings.warn(
                f"compute_aa_er: empty predicted tensor: {peptides_predicted}"
            )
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
