# -*- coding: utf-8 -*-
"""metrics.py: Metrics for evaluating peptide sequence predictions."""

import string
from abc import ABC
from collections import Counter

import torch
import torchmetrics

from alphapeptseq.tokenization.sequence_tokeniser import Alphabet


class PeptideMetric(torchmetrics.Metric, ABC):
    """Abstract base class for peptide metrics."""

    def __init__(self, alphabet: Alphabet):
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
        mapping = self.single_char_mapping
        pred_strings = []
        for pred in preds:
            pred_string = "".join(
                [mapping[idx.item()] for idx in pred if idx != padding_idx]
            )
            pred_strings.append(pred_string)

        target_strings = []
        for tgt in target:
            tgt_string = "".join(
                [mapping[idx.item()] for idx in tgt if idx != padding_idx]
            )
            target_strings.append(tgt_string)
        return pred_strings, target_strings


class PeptideRecovery(PeptideMetric):
    """Metric for calculating the recovery of peptide sequences.

    This class compares predicted and target sequences to determine
    the proportion of exact matches across a specified dimension.
    """

    def __init__(self, dim: int = 1, alphabet: Alphabet = None):
        super().__init__(alphabet=alphabet)
        self.dim = dim
        self.add_state(
            "matches", default=torch.tensor(0.0), dist_reduce_fx="sum"
        )
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        """
        Update the state with the predicted and target sequences.

        Args
        ----
            preds (torch.Tensor): The predicted sequences.
            target (torch.Tensor): The target sequences.
        """
        preds = preds.cpu()
        target = target.cpu()
        # Create mask for non-padding entries and entries before first EOS
        padding_mask = (target != self.alphabet.padding_idx)

        # Find first EOS token in predictions (if any)
        eos_mask = (preds == self.alphabet.eos_idx)
        # Cumsum does not work on CUDA with the deterministic flag, so we moved
        # it to the CPU
        first_eos = eos_mask.float().cumsum(dim=self.dim) <= 1

        # Combine masks to only compare valid positions
        valid_mask = padding_mask & first_eos

        # Compare predictions and targets only for valid positions
        match = (preds == target) & valid_mask

        # For positions that are not valid, set match to True so they don't affect the 'all'
        match_filled = torch.where(valid_mask, match, torch.tensor(True, dtype=torch.bool))

        # Only count as match if all valid positions match in the sequence
        sequence_match = match_filled.all(dim=self.dim)

        self.matches += sequence_match.sum()

        # Total is number of sequences with at least one valid position
        self.total += valid_mask.any(dim=self.dim).sum()

    def compute(self):
        """
        Compute the final performance metric.

        Returns
        -------
            torch.Tensor: The final performance metric.
        """
        return (
            self.matches / self.total if self.total > 0 else torch.tensor(0.0)
        )


class PeptideLevenshtein(PeptideMetric, torchmetrics.text.EditDistance):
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
        self, substitution_cost: float = 1.0, alphabet: Alphabet = None
    ):
        """
        Initialize the Levenshtein distance metric.

        Parameters
        ----------
        substitution_cost : float, optional
            The cost of substituting one character for another in the Levenshtein
                distance calculation.
            Default is 1.0.
        alphabet : Alphabet, optional
            The Alphabet object containing the mapping between tokens and indices.
            This is used to convert the predicted and target indices back to characters
            for string comparison.
        """
        super().__init__(alphabet=alphabet)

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

        super().update(pred_strings, target_strings)

    def compute(self):
        """Compute the final performance metric."""
        return super().compute()


class PeptideJaccard(PeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences.

    Notes
    -----
    Often it's easier to predict the type of AAs predicted but harder to predict
    the order of the (modified) AAs.
    """

    def __init__(self, alphabet: Alphabet = None):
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


class PeptideJaccardCount(PeptideMetric):
    """Compute the Jaccard similarity between predicted and target peptide sequences."""

    def __init__(self, alphabet: Alphabet = None):
        super().__init__(alphabet=alphabet)
        self.add_state(
            "value_count_matches",
            default=torch.tensor(0.0),
            dist_reduce_fx="sum",
        )
        self.add_state(
            "total", default=torch.tensor(0.0), dist_reduce_fx="sum"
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
            self.total += 1

    def compute(self):
        """Compute the final performance metric."""
        return (
            self.value_count_matches / self.total
            if self.total > 0
            else torch.tensor(0.0)
        )
