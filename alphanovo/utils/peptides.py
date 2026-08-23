"""Shared peptide-sequence helpers."""


def normalize_peptide_sequence(sequence: str) -> str:
    """Normalize case, whitespace, and mass-indistinguishable I/L residues."""
    return sequence.strip().upper().replace("L", "I")
