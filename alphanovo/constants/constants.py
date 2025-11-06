"""Biochemical constants for peptide sequences."""

import os

import yaml
from alphabase.constants.aa import aa_formula
from alphabase.constants.modification import MOD_DF

# Load vocabulary configuration
VOCABULARY = {}
vocabulary_path = os.path.join(os.path.dirname(__file__), "vocabulary.yaml")
with open(vocabulary_path) as file:
    VOCABULARY = yaml.safe_load(file)


def generate_amino_acids() -> list[str]:
    """Generate list of standard amino acids from alphabase.

    Returns
    -------
    list[str]
        List of single-letter amino acid codes.
    """
    return aa_formula[aa_formula["smiles"].notna()].index.tolist()


def generate_modifications() -> dict[str, float]:
    """Generate dictionary of allowed post-translational modifications.

    Returns
    -------
    dict[str, float]
        Dictionary mapping modification names (in brackets) to their mass deltas.
    """
    allowed_modifications = {
        "Acetyl@Any_N-term",
        "Acetyl@K",
        "Acetyl@Protein_N-term",
        "Carbamidomethyl@C",
        "Deamidated@N",
        "Deamidated@Q",
        "GG@K",
        "GG@Protein_N-term",
        "Gln->pyro-Glu@Q^Any_N-term",
        "Glu->pyro-Glu@E^Any_N-term",
        "Oxidation@M",
        "Phospho@S",
        "Phospho@T",
        "Amidated@Any_C-term",
    }
    # TODO: add Phospho@Y, Carbamyl@Any_N-term
    mod_df = MOD_DF[MOD_DF["mod_name"].isin(allowed_modifications)]
    return {f"[{name}]": mass for name, mass in zip(mod_df["mod_name"], mod_df["mass"], strict=False)}


# Biochemical constants - the source of truth
AMINO_ACIDS = generate_amino_acids()
MODIFICATIONS = generate_modifications()

# Chemical equivalences based on molecular structure
# These represent tokens that are chemically equivalent
SMILES_EQUIVALENCES = {
    "[Deamidated@N]": "D",  # Deamidated asparagine → aspartic acid
    "[Deamidated@Q]": "E",  # Deamidated glutamine → glutamic acid
}

__all__ = [
    "AMINO_ACIDS",
    "MODIFICATIONS",
    "SMILES_EQUIVALENCES",
    "VOCABULARY",
]
