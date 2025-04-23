# -*- coding: utf-8 -*-
"""metrics.py: Metrics for evaluating peptide sequence predictions.

TODO:
- Make an ABC called AbstractMetric that formats the tensor and removes special
tokens in the same way for all metrics. Should combine _remove_special_tokens
and _mask_special_and_irrelevant_tokens

"""

import string
from abc import ABC, abstractmethod
from collections import Counter

import torch
import torchmetrics

from alphapeptseq.tokenization.sequence_tokeniser import Alphabet


class AbstractPeptideMetric(torchmetrics.Metric, ABC):
    """Base class for peptide metrics (can be peptide-level or AA-level metrics)."""

    def __init__(
        self,
        alphabet: Alphabet,
    ):
        super().__init__()
        self.alphabet = alphabet
        self.single_char_mapping = self.build_single_char_mapping()

    def build_single_char_mapping(self):
        """
        Build a mapping from tokens to single characters.

        This is used to convert the predicted and target token indices back to
        single character strings (instead of multi char abbreviation of the PTM),
        using a mapping that ensures unique characters for each token.
        Special tokens and modifications are mapped to unique ASCII characters
        to maintain distinctness. If we run out of ASCII characters, we raise an
        error.
        """
        set_of_alternative_chars = string.ascii_lowercase
        char_mapping = {}
        used_chars = set()
        for k, v in self.alphabet.tok_to_idx.items():
            # Map tokens longer than 1 char to lowercase ascii
            if len(k) > 1:
                # Find first unused lowercase letter
                for c in set_of_alternative_chars:
                    if c == set_of_alternative_chars[-1]:
                        raise ValueError(
                            "No more unused lowercase letters, to expand "
                            "alphabet consider using a different set of "
                            "alternative characters."
                        )
                    if c not in used_chars:
                        used_chars.add(c)
                        char_mapping[c] = v
                        break
            else:
                char_mapping[k] = v
        assert len(char_mapping) == len(
            self.alphabet.tok_to_idx
        ), "Number of mapped characters does not match number of tokens"
        # Swap keys and values
        return {v: k for k, v in char_mapping.items()}

    def _convert_to_strings(self, preds: torch.Tensor, target: torch.Tensor):
        padding_idx = self.alphabet.padding_idx
        cls_idx = self.alphabet.cls_idx
        eos_idx = self.alphabet.eos_idx
        mapping = self.single_char_mapping

        pred_strings = [
            self._convert_sequence_to_string(
                pred, mapping, padding_idx, cls_idx, eos_idx
            )
            for pred in preds
        ]

        target_strings = [
            self._convert_sequence_to_string(
                tgt, mapping, padding_idx, cls_idx, eos_idx
            )
            for tgt in target
        ]
        return pred_strings, target_strings

    @staticmethod
    def _convert_sequence_to_string(
        seq, mapping, padding_idx, cls_idx, eos_idx
    ):
        eos_pos = (seq == eos_idx).nonzero()
        if len(eos_pos) > 0:
            seq = seq[: eos_pos[0]]

        return "".join(
            [
                mapping[idx.item()]
                for idx in seq
                if idx not in [padding_idx, cls_idx, eos_idx]
            ]
        )

    def _pad_to_length(self, tensor: torch.Tensor, length: int) -> torch.Tensor:
        """Pad tensor to specified length with padding_idx."""
        if tensor.size(1) < length:
            padding = torch.full(
                (tensor.size(0), length - tensor.size(1)),
                self.alphabet.padding_idx,
                dtype=tensor.dtype,
            )
            return torch.cat([tensor, padding], dim=1)
        return tensor

    @abstractmethod
    def update(self, preds: torch.Tensor, target: torch.Tensor):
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

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        pred_strings, target_strings = self._convert_to_strings(preds, target)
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
        return self.matches.sum() / len(self.matches)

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

    def update(self, preds: torch.Tensor, target: torch.Tensor):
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
        pred_strings, target_strings = self._convert_to_strings(preds, target)

        self.edit_distance.update(pred_strings, target_strings)

    def compute(self):
        """Compute the final performance metric."""
        return self.edit_distance.compute()

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.edit_distance.reset()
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
    ):
        super().__init__(alphabet=alphabet)
        self.add_state(
            "jaccard", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Update the state with the predicted and target sequences.

        TODO:
        - Maybe circumvent the need to convert to strings by using the tokens
            directly?
        """
        pred_strings, target_strings = self._convert_to_strings(preds, target)
        for pred_string, target_string in zip(pred_strings, target_strings):
            unique_pred_chars = set(pred_string)
            unique_target_chars = set(target_string)
            self.jaccard += len(unique_pred_chars & unique_target_chars) / len(
                unique_pred_chars | unique_target_chars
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

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Update the state with the predicted and target sequences."""
        pred_strings, target_strings = self._convert_to_strings(preds, target)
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

    def _remove_special_tokens(self, tensor):
        """Remove CLS, EOS and padding tokens from tensor."""
        cleaned_sequences = []
        for row in tensor:
            seq_tokens = []
            skip_cls = True
            for token in row:
                if skip_cls and token == self.alphabet.cls_idx:
                    skip_cls = False
                    continue
                skip_cls = False

                if (
                    token == self.alphabet.eos_idx
                    or token == self.alphabet.padding_idx
                ):
                    break

                seq_tokens.append(token)

            cleaned_sequences.append(torch.tensor(seq_tokens, dtype=row.dtype))

        if not cleaned_sequences:
            return torch.empty((0, 0), dtype=tensor.dtype)

        max_len = max(len(seq) for seq in cleaned_sequences)
        padded = []
        for seq in cleaned_sequences:
            if len(seq) < max_len:
                pad_size = max_len - len(seq)
                seq = torch.cat(
                    [
                        seq,
                        torch.full(
                            (pad_size,),
                            self.alphabet.padding_idx,
                            dtype=seq.dtype,
                        ),
                    ]
                )
            padded.append(seq)

        return torch.stack(padded)

    def _compute_sequence_metric(self, pred, tgt):
        """Compute metric for a single sequence pair after masking padding tokens."""

        self.metric = self.metric.cpu()
        return self.metric(pred, tgt)

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """Update state after removing special tokens."""
        clean_preds = self._remove_special_tokens(preds)
        clean_target = self._remove_special_tokens(target)

        max_len = max(clean_preds.size(1), clean_target.size(1))
        clean_preds = self._pad_to_length(clean_preds, max_len)
        clean_target = self._pad_to_length(clean_target, max_len)

        # Calculate metric for each pair
        metric_values = torch.stack(
            [
                self._compute_sequence_metric(pred, tgt)
                for pred, tgt in zip(clean_preds, clean_target)
            ]
        )

        self.sequence_metrics = torch.cat(
            [self.sequence_metrics, metric_values]
        )

    def compute(self):
        """Compute the wrapped metric."""

        return self.sequence_metrics.mean()

    def reset(self):
        """Reset the state of the metric."""
        super().reset()
        self.sequence_metrics = torch.tensor([])
