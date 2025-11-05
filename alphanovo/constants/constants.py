import os

import yaml
from alphabase.constants.aa import AA_ASCII_MASS, aa_formula
from alphabase.constants.modification import MOD_DF

VOCABULARY = {}
# Load the vocabulary
vocabulary_path = os.path.join(os.path.dirname(__file__), "vocabulary.yaml")
with open(vocabulary_path) as file:
    VOCABULARY = yaml.safe_load(file)


def generate_amino_acids() -> list[str]:
    return aa_formula[aa_formula["smiles"].notna()].index.tolist()


def generate_modifications() -> dict[str, float]:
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


def update_masses_dict(masses_dict: dict[str, float], modifications: dict[str, float]) -> dict[str, float]:
    """
    Update the masses dictionary with the masses of the modifications.

    Args:
        masses_dict (dict): Dictionary mapping amino acids to their masses
        modifications (dict): Dictionary mapping modifications to their mass deltas

    Returns
    -------
        dict: Updated masses dictionary with modification masses

    Raises
    ------
        ValueError: If AMINO_ACIDS is empty or not properly initialized
        ValueError: If a modification references an amino acid that doesn't exist in masses_dict
    """
    if not AMINO_ACIDS:
        raise ValueError("AMINO_ACIDS global constant is empty or not properly initialized")

    for mod, mass in modifications.items():
        _mod_name, location = mod[1:-1].split("@")
        if location in AMINO_ACIDS or "^" in location:
            # For AA modifications or special cases like 'Q^Any_N-term'
            base_aa = location.split("^")[0] if "^" in location else location
            if base_aa not in masses_dict:
                raise ValueError(f"Modification {mod} references unknown amino acid {base_aa}")
            masses_dict[mod] = masses_dict[base_aa] + mass
        else:
            # For terminal modifications
            masses_dict[mod] = mass
    return masses_dict


def round_masses(masses_dict: dict[str, float]) -> dict[str, float]:
    """Round the masses to the nearest integer."""
    for mod, mass in masses_dict.items():
        masses_dict[mod] = round(mass, 4)
    return masses_dict


def generate_masses_dict() -> dict[str, float]:
    masses_dict = {aa: AA_ASCII_MASS[ord(aa)] for aa in AMINO_ACIDS}
    masses_dict = update_masses_dict(masses_dict, MODIFICATIONS)
    # Add special tokens with mass 0
    special_tokens = ["<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>"]
    for token in special_tokens:
        masses_dict[token] = 0.0
    return round_masses(masses_dict)


def generate_tokens_dict() -> list[str]:
    tokens = ["<pad>", "<unk>", "<cls>", "<sep>", "<eos>", "<mask>"]
    tokens.extend(AMINO_ACIDS)
    tokens.extend(MODIFICATIONS.keys())
    return tokens


def generate_mass_equivalences(mass_tolerance: float = 0.0001) -> dict[str, str]:
    """
    Generate a dictionary of mass equivalences for amino acids and modifications.

    This function identifies tokens that have the same mass within a specified tolerance
    and maps them to the same representative token.

    Note: The tolerance is required because the masses are not rounded properly in
    alphabase.

    Args:
        mass_tolerance (float, optional): The mass tolerance for equivalence.
            Defaults to 0.0001.

    Returns
    -------
        Dict[str, str]: A dictionary mapping tokens to their mass-equivalent representatives.
    """
    mass_equivalences = {}

    mass_groups = {}
    for token, mass in MASSES.items():
        if token.startswith("<") and token.endswith(">"):
            continue

        found_group = False
        for group_mass, group_tokens in mass_groups.items():
            if abs(mass - group_mass) < mass_tolerance:
                group_tokens.append(token)
                found_group = True
                break

        if not found_group:
            mass_groups[mass] = [token]

    for group_tokens in mass_groups.values():
        if len(group_tokens) > 1:
            representative = group_tokens[0]
            for token in group_tokens[1:]:
                mass_equivalences[token] = representative

    return mass_equivalences


# Global variables for the alphabet

AMINO_ACIDS = generate_amino_acids()
MODIFICATIONS = generate_modifications()
MASSES = generate_masses_dict()
TOKENS = generate_tokens_dict()
SMILES_EQUIVALENCES = {
    "[Deamidated@N]": "D",
    "[Deamidated@Q]": "E",
}
MASS_EQUIVALENCES = generate_mass_equivalences()
