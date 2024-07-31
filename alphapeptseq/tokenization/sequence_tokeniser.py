from typing import Sequence, Tuple
import torch
import pandas as pd
import re

from alphabase.constants.aa import AA_Formula


amino_acids = AA_Formula[AA_Formula["smiles"].notna()].index.tolist()
modifications = [
    "Carbamidomethyl",
    "Oxidation",
    "GlyGly",
    "Deamidated",
    "Gln->pyro-Glu",
    "Glu->pyro-Glu",
    "Phospho",
    "Acetyl",
    "Pyridylethyl",
    "Methylthio",
    "Dicarbamidomethyl",
    "Met->Hse",
]

tokens = amino_acids.copy()
tokens.extend(modifications)
tokens.extend(["<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>"])


class Alphabet:
    def __init__(self, tokens):
        self.tokens = tokens
        self.tok_to_idx = {tok: i for i, tok in enumerate(tokens)}
        self.padding_idx = self.tok_to_idx["<pad>"]
        self.cls_idx = self.tok_to_idx["<cls>"]
        self.eos_idx = self.tok_to_idx["<eos>"]
        self.mask_idx = self.tok_to_idx["<mask>"]
        self.unk_idx = self.tok_to_idx["<unk>"]

    def tokenize(self, sequence):
        pattern = r"([A-Z])(?:\[([^\]]+)\])?"
        return [
            token
            for match in re.finditer(pattern, sequence)
            for token in match.groups()
            if token
        ]

    def encode(self, sequence):
        return [
            self.tok_to_idx.get(tok, self.unk_idx) for tok in self.tokenize(sequence)
        ]

    def decode(self, indices):
        tokens = [self.tokens[i] for i in indices if i < len(self.tokens)]
        sequence = ""
        i = 0
        while i < len(tokens):
            if tokens[i] in amino_acids:
                if i + 1 < len(tokens) and tokens[i + 1] in modifications:
                    sequence += f"{tokens[i]}[{tokens[i+1]}]"
                    i += 2
                else:
                    sequence += tokens[i]
                    i += 1
            else:
                sequence += tokens[i]
                i += 1
        return sequence


def apply_modifications(sequence: str, mods: str) -> str:
    mod_list = mods.split(",")
    for mod in mod_list:
        ptm, aa = mod.split("@")
        sequence = sequence.replace(aa, f"{aa}[{ptm}]", 1)
    return sequence


class BatchConverter:
    def __init__(self, alphabet, truncation_seq_length: int = None):
        self.alphabet = alphabet
        self.truncation_seq_length = truncation_seq_length

    def __call__(self, raw_batch: Sequence[Tuple[str, str]]):
        batch_size = len(raw_batch)
        batch_labels, seq_str_list = zip(*raw_batch)
        seq_encoded_list = [self.alphabet.encode(seq_str) for seq_str in seq_str_list]

        # Add CLS token at the beginning and EOS token at the end of each sequence
        seq_encoded_list = [
            [self.alphabet.cls_idx] + seq + [self.alphabet.eos_idx]
            for seq in seq_encoded_list
        ]

        if self.truncation_seq_length:
            seq_encoded_list = [
                seq[: self.truncation_seq_length] for seq in seq_encoded_list
            ]

        max_len = max(len(seq) for seq in seq_encoded_list)
        tokens = torch.full(
            (batch_size, max_len), self.alphabet.padding_idx, dtype=torch.long
        )

        for i, seq in enumerate(seq_encoded_list):
            tokens[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)

        return batch_labels, seq_str_list, tokens

    def process_dataframe(self, df: pd.DataFrame):
        processed_data = []
        for _, row in df.iterrows():
            modified_seq = apply_modifications(row["sequence"], row["mods"])
            processed_data.append((row["sequence"], modified_seq))
        return self(processed_data)


# Example usage
alphabet = Alphabet(tokens)
batch_converter = BatchConverter(alphabet, truncation_seq_length=100)

# Create a sample DataFrame
data = {"sequence": ["AVCVLK"], "mod_sites": [2], "mods": ["Carbamidomethyl@C"]}

df = pd.DataFrame(data)

# Process the DataFrame
result = batch_converter.process_dataframe(df)
print("Labels:", result[0])
print("Original Sequences:", result[1])
print("Encoded Sequences:")
print(result[2])
print("Decoded Sequences:")
for seq in result[2]:
    print(alphabet.decode(seq.tolist()))

# Print token meanings for the first sequence
print("\nToken meanings for the first sequence:")
for token in result[2][0]:
    if token.item() != alphabet.padding_idx:
        print(f"{token.item()}: {alphabet.tokens[token.item()]}")

# Print total number of tokens
print(f"\nTotal number of tokens: {len(alphabet.tokens)}")
