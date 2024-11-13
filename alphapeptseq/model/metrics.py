import torch
import torchmetrics
from alphapeptseq.tokenization.sequence_tokeniser import Alphabet
import string


class PeptideRecovery(torchmetrics.Metric):
    def __init__(self, dim: int = 1):
        super().__init__()
        self.dim = dim
        self.add_state("matches", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0), dist_reduce_fx="sum")

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # Compare the predictions and targets
        match = (preds == target).float()
        # Only if all the rows match, we count the match
        self.matches += match.all(dim=self.dim).sum()
        # Sum up the total number of elements, which is the number of peptides (batch size)
        self.total += match.shape[0]

    def compute(self):
        return self.matches / self.total if self.total > 0 else torch.tensor(0.0)


class PeptideLevenshtein(torchmetrics.text.EditDistance):
    def __init__(self, substitution_cost: float = 1.0, alphabet: Alphabet = None):
        super().__init__()
        self.alphabet = alphabet
        self.substitution_cost = substitution_cost
        self.mapping = alphabet.tok_to_idx
        # Transform all the keys to single characters making sure that they are unique
        # Create a mapping from indices to single unique characters
        # Use special characters for special tokens and modifications
        self.single_char_mapping = self.build_single_char_mapping()

    def build_single_char_mapping(self):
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

    def update(self, preds: torch.Tensor, target: torch.Tensor):
        # Convert indices to strings
        mapping = self.single_char_mapping
        padding_idx = self.alphabet.padding_idx

        pred_strings = []
        for pred in preds:
            pred_string = "".join([mapping[idx.item()] for idx in pred if idx != padding_idx])
            pred_strings.append(pred_string)

        target_strings = []
        for tgt in target:
            tgt_string = "".join([mapping[idx.item()] for idx in tgt if idx != padding_idx])
            target_strings.append(tgt_string)

        super().update(pred_strings, target_strings)
