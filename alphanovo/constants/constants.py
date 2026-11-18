"""Biochemical constants for peptide sequences."""

import os
from collections.abc import Mapping

import yaml
from alphabase.constants.aa import aa_formula
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide.fragment import filter_valid_charged_frag_types, get_charged_frag_types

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


METAPTCM_MODIFICATIONS: tuple[str, ...] = (
    "Acetyl@Any_N-term",
    "Acetyl@K",
    "Acetyl@Protein_N-term",
    "Amidated@Any_C-term",
    "Ammonia-loss@C^Any_N-term",
    "Benzyl-TA-Succinamide@Any_N-term",
    "Benzyl-TA-Succinamide@K",
    "Benzyl-TA@Any_N-term",
    "Benzyl-TA@K",
    "Benzyl@Any_N-term",
    "Benzyl@K",
    "Biotin@K",
    "Butyryl@K",
    "Carbamidomethyl@C",
    "Carbamidomethyl@M",
    "Crotonaldehyde@K",
    "Crotonyl@K",
    "Cysteinyl@C",
    "Deamidated@N",
    "Deamidated@Q",
    "Deamidated@R",
    "DiLeu4plex@Any_N-term",
    "DiLeu4plex@K",
    "DiLeu4plex@S",
    "DiLeu4plex@T",
    "DiLeu4plex@Y",
    "Dimethyl:2H(4)13C(2)@Any_N-term",
    "Dimethyl:2H(4)13C(2)@K",
    "Dimethyl@Any_N-term",
    "Dimethyl@K",
    "Dimethyl@R",
    "Formyl@Any_N-term",
    "Formyl@K",
    "Formyl@S",
    "Formyl@T",
    "GG@Any_N-term",
    "GG@K",
    "GG@Protein_N-term",
    "GG@S",
    "GG@T",
    "Glc-TA-Succinamide@Any_N-term",
    "Glc-TA-Succinamide@K",
    "Glc-TA@Any_N-term",
    "Glc-TA@K",
    "Gln->pyro-Glu@Q^Any_N-term",
    "Glu->pyro-Glu@E^Any_N-term",
    "Gluratylation@K",
    "GlyGly@K",
    "Lactyl@Any_N-term",
    "Lactyl@K",
    "Malonyl@K",
    "Met->Hse@M^Any_C-term",
    "Methyl@K",
    "Methyl@R",
    "Methylthio@C",
    "Nitro@Y",
    "Oxidation@M",
    "PSMtag@Any_N-term",
    "PSMtag@K",
    "PSMtag@S",
    "PSMtag@T",
    "Phospho@D",
    "Phospho@H",
    "Phospho@S",
    "Phospho@T",
    "Phospho@Y",
    "Pro->(1R,3S,5R)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P",
    "Pro->(1S,3S,5S)-2-Azabicyclo[3.1.0]hexane-3-carboxylic_acid@P",
    "Pro->(2S)-1,3-thiazolidine-2-carboxylic_acid@P",
    "Pro->(2S,3aS,7aS)-Octahydro-1H-indole-2-carboxylic_acid@P",
    "Pro->(2S,4R)-4-fluoroproline@P",
    "Pro->(2S,4R)-4-hydroxyproline@P",
    "Pro->(2S,4S)-4fluoroproline@P",
    "Pro->(4R)-1,3-Thiazolidine-4-carboxylic_acid@P",
    "Pro->(DL)-5-trifluoromethylproline@P",
    "Pro->(DL)-pipecolic_acid@P",
    "Pro->3,4-Dehydro-L-proline@P",
    "Propionyl@Any_N-term",
    "Propionyl@K",
    "Pyridylethyl@C",
    "SATA-Succinamide@Any_N-term",
    "SATA-Succinamide@K",
    "SATA@Any_N-term",
    "SATA@K",
    "SATP-Succinamide@Any_N-term",
    "SATP-Succinamide@K",
    "SATP@Any_N-term",
    "SATP@K",
    "Succinyl@K",
    "TMT6plex@Any_N-term",
    "TMT6plex@K",
    "TMT6plex@S",
    "TMT6plex@T",
    "TMT6plex@Y",
    "TMTpro@Any_N-term",
    "TMTpro@K",
    "Trimethyl@K",
    "YnLactyl@Any_N-term",
    "YnLactyl@K",
    "hydroxyisobutyryl@K",
    "iTRAQ4plex@Any_N-term",
    "iTRAQ4plex@K",
    "mTRAQ:13C(6)15N(2)@Any_N-term",
    "mTRAQ:13C(6)15N(2)@K",
    "mTRAQ@Any_N-term",
    "mTRAQ@K",
    "mTRAQ@S",
    "mTRAQ@T",
    "mTRAQ@Y",
)

# Names the corpus and alphabet use that alphabase registers under a different spelling. Each
# aliased pair is the same Unimod entry, so rewriting the name never changes the modification,
# only whether a lookup finds it. alphabase's modification (mass) table defines GG@K but not
# GlyGly@K (both Unimod:121).
MODIFICATION_ALIASES: dict[str, str] = {
    "Gluratylation@K": "Glutarylation@K",
    "GlyGly@K": "GG@K",
}

# Kontext preprocessing uses TMT10plex names for N-terminal and lysine TMT6plex labels;
# both kit names describe the same Unimod entry (737).
KONTEXT_MOD_ALIASES: dict[str, str] = {
    **MODIFICATION_ALIASES,
    "TMT6plex@Any_N-term": "TMT10plex@Any_N-term",
    "TMT6plex@K": "TMT10plex@K",
}


def normalize_mod_names(mods: str, aliases: Mapping[str, str]) -> str:
    """Rewrite modification names to the spelling an alphabase table defines.

    Parameters
    ----------
    mods : str
        Semicolon-separated alphabase modification names for one peptide.
    aliases : Mapping[str, str]
        Alias table, ``MODIFICATION_ALIASES`` or ``KONTEXT_MOD_ALIASES``.

    Returns
    -------
    str
        The same list with aliased names substituted.

    Example
    -------
    >>> from alphanovo.constants import KONTEXT_MOD_ALIASES, normalize_mod_names
    >>> normalize_mod_names("TMT6plex@K;Oxidation@M", KONTEXT_MOD_ALIASES)
    'TMT10plex@K;Oxidation@M'
    >>> normalize_mod_names("", KONTEXT_MOD_ALIASES)
    ''
    """
    if not mods:
        return mods
    return ";".join(aliases.get(name, name) for name in mods.split(";"))


def generate_modifications() -> dict[str, float]:
    """Generate dictionary of allowed post-translational modifications.

    Returns
    -------
    dict[str, float]
        Dictionary mapping modification names (in brackets) to their mass deltas.
    """
    return {f"[{name}]": float(MOD_MASS[MODIFICATION_ALIASES.get(name, name)]) for name in METAPTCM_MODIFICATIONS}


# Biochemical constants - the source of truth
AMINO_ACIDS = generate_amino_acids()
MODIFICATIONS = generate_modifications()

# Chemical equivalences based on molecular structure
# These represent tokens that are chemically equivalent
# TODO: Give Acetyl@Protein_N-term and Acetyl@Any_N-term one model token in the
# next vocabulary revision. Existing checkpoints use separate decoder IDs for them.
SMILES_EQUIVALENCES = {
    "[Deamidated@N]": "D",  # Deamidated asparagine → aspartic acid
    "[Deamidated@Q]": "E",  # Deamidated glutamine → glutamic acid
}

# Residue combinations whose masses differ by less than this are indistinguishable at instrument resolution
INSTRUMENT_MASS_TOL_DA = 0.02

CHARGED_FRAG_TYPES = filter_valid_charged_frag_types(
    get_charged_frag_types(
        ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"],
        max_frag_charge=2,
    )
)

__all__ = [
    "AMINO_ACIDS",
    "CHARGED_FRAG_TYPES",
    "INSTRUMENT_MASS_TOL_DA",
    "METAPTCM_MODIFICATIONS",
    "MODIFICATIONS",
    "SMILES_EQUIVALENCES",
    "VOCABULARY",
]
