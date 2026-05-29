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
        "Cysteinyl@C",
        "Deamidated@N",
        "Deamidated@Q",
        "Dimethyl@Any_N-term",
        "Dimethyl@K",
        "Dimethyl:2H(4)13C(2)@Any_N-term",
        "Dimethyl:2H(4)13C(2)@K",
        "DiLeu4plex@Any_N-term",
        "DiLeu4plex@K",
        "GG@K",
        "GG@Protein_N-term",
        "Gln->pyro-Glu@Q^Any_N-term",
        "Glu->pyro-Glu@E^Any_N-term",
        "Crotonyl@K",
        "hydroxyisobutyryl@K",
        "iTRAQ4plex@Any_N-term",
        "iTRAQ4plex@K",
        "mTRAQ@Any_N-term",
        "mTRAQ@K",
        "mTRAQ:13C(6)15N(2)@Any_N-term",
        "mTRAQ:13C(6)15N(2)@K",
        "Nitro@Y",
        "Oxidation@M",
        "Phospho@S",
        "Phospho@T",
        "Phospho@Y",
        "Propionyl@K",
        "PSMtag@Any_N-term",
        "PSMtag@K",
        "TMT6plex@Any_N-term",
        "TMT6plex@K",
        "TMT6plex@S",
        "TMT6plex@T",
        "TMT6plex@Y",
        "TMTpro@Any_N-term",
        "TMTpro@K",
        "Amidated@Any_C-term",
    }
    # TODO: add Carbamyl@Any_N-term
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
