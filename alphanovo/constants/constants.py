"""Biochemical constants for peptide sequences."""

import os

import yaml
from alphabase.constants.modification import MOD_MASS
from alphabase.peptide.fragment import filter_valid_charged_frag_types, get_charged_frag_types

# Token decoding uses these labels to distinguish termini from amino-acid sites.
# Strip AlphaBase residue qualifiers, e.g. Q^Any_N-term, when building the terminal-label set.
MODIFICATION_TERMINI = frozenset(
    name.rsplit("@", 1)[1].rsplit("^", 1)[-1] for name in MOD_DF["mod_name"] if name.endswith(("_N-term", "_C-term"))
)

# Load vocabulary configuration
VOCABULARY = {}
vocabulary_path = os.path.join(os.path.dirname(__file__), "vocabulary.yaml")
with open(vocabulary_path) as file:
    VOCABULARY = yaml.safe_load(file)


AMINO_ACIDS: tuple[str, ...] = tuple("ACDEFGHIKLMNPQRSTVWY")

MODIFICATION_NAMES: tuple[str, ...] = (
    "Acetyl@Any_N-term",
    "Acetyl@K",
    "Amidated@Any_C-term",
    "Amidated@Protein_C-term",
    "Ammonia-loss@C^Any_N-term",
    "Ammonia-loss@N",
    "Arg->Orn@R",
    "Benzyl-TA-Succinamide@Any_N-term",
    "Benzyl-TA-Succinamide@K",
    "Benzyl-TA@Any_N-term",
    "Benzyl-TA@K",
    "Benzyl@Any_N-term",
    "Benzyl@K",
    "Biotin@Any_N-term",
    "Biotin@K",
    "Butyryl@K",
    "Carbamidomethyl@C",
    "Carbamidomethyl@M",
    "Carbamyl@Any_N-term",
    "Carbamyl@K",
    "Carboxymethyl@Any_N-term",
    "Carboxymethyl@C",
    "Carboxymethyl@K",
    "Cation:Fe[III]@D",
    "Cation:Fe[III]@E",
    "Crotonaldehyde@K",
    "Crotonyl@K",
    "Cysteinyl@C",
    "Deamidated@N",
    "Deamidated@Q",
    "Deamidated@R",
    "Dehydrated@D",
    "Dehydrated@S",
    "Dehydrated@T",
    "Dehydro@C",
    "Deoxy@S",
    "DiLeu4plex@Any_N-term",
    "DiLeu4plex@K",
    "DiLeu4plex@S",
    "DiLeu4plex@T",
    "DiLeu4plex@Y",
    "Dimethyl:2H(4)13C(2)@Any_N-term",
    "Dimethyl:2H(4)13C(2)@K",
    "Dimethyl:2H(4)@Any_N-term",
    "Dimethyl:2H(4)@K",
    "Dimethyl:2H(6)13C(2)@Any_N-term",
    "Dimethyl:2H(6)13C(2)@K",
    "Dimethyl@Any_N-term",
    "Dimethyl@K",
    "Dimethyl@R",
    "Dioxidation@M",
    "Dioxidation@W",
    "Formyl@Any_N-term",
    "Formyl@K",
    "Formyl@S",
    "Formyl@T",
    "GG@Any_N-term",
    "GG@K",
    "GG@S",
    "GG@T",
    "Glc-TA-Succinamide@Any_N-term",
    "Glc-TA-Succinamide@K",
    "Glc-TA@Any_N-term",
    "Glc-TA@K",
    "Gln->pyro-Glu@Q^Any_N-term",
    "Glu->pyro-Glu@E^Any_N-term",
    "Glutarylation@K",
    "Glutathione@C",
    "Hex@S",
    "Hex@T",
    "Hex@W",
    "HexNAc@N",
    "His->Asp@H",
    "Label:13C(6)15N(1)@I",
    "Label:13C(6)15N(1)@L",
    "Label:13C(6)15N(2)@K",
    "Label:13C(6)15N(4)@R",
    "Label:13C(6)@R",
    "Label:18O(1)@Any_C-term",
    "Label:18O(2)@Any_C-term",
    "Label:2H(4)@K",
    "Lactyl@Any_N-term",
    "Lactyl@K",
    "Malonyl@K",
    "Met->Hse@M^Any_C-term",
    "Methyl@Any_C-term",
    "Methyl@Any_N-term",
    "Methyl@K",
    "Methyl@R",
    "Methylthio@C",
    "Myristoyl@K",
    "Nethylmaleimide@C",
    "Nitro@Y",
    "Oxidation@C",
    "Oxidation@D",
    "Oxidation@F",
    "Oxidation@H",
    "Oxidation@K",
    "Oxidation@M",
    "Oxidation@N",
    "Oxidation@P",
    "Oxidation@R",
    "Oxidation@W",
    "Oxidation@Y",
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
    "Propionamide@Any_N-term",
    "Propionamide@C",
    "Propionamide@K",
    "Propionyl@Any_N-term",
    "Propionyl@K",
    "Pyridylethyl@C",
    "Pyro-carbamidomethyl@C^Any_N-term",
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
    "TMT@Any_N-term",
    "TMT@K",
    "TMTpro@Any_N-term",
    "TMTpro@K",
    "Trimethyl@K",
    "Trioxidation@C",
    "Xlink:DSPP[228]@K",
    "Xlink:DSS[156]@K",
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

MODIFICATIONS: dict[str, float] = {f"[{name}]": float(MOD_MASS[name]) for name in MODIFICATION_NAMES}

# Chemical equivalences based on molecular structure
# These represent tokens that are chemically equivalent
SMILES_EQUIVALENCES = {
    "[Deamidated@N]": "D",  # Deamidated asparagine → aspartic acid
    "[Deamidated@Q]": "E",  # Deamidated glutamine → glutamic acid
}

# Residue combinations whose masses differ by less than this are indistinguishable at instrument resolution
INSTRUMENT_MASS_TOL_DA = 0.02

# Fragment annotation reproduces AlphaBase's annotate_fragments_flat at its default tolerance
FRAGMENT_MASS_TOL_PPM = 20.0

CHARGED_FRAG_TYPES = filter_valid_charged_frag_types(
    get_charged_frag_types(
        ["a", "x", "b", "y", "c", "z", "b_NH3", "y_NH3", "b_H2O", "y_H2O", "c_lossH", "z_addH"],
        max_frag_charge=2,
    )
)

__all__ = [
    "AMINO_ACIDS",
    "CHARGED_FRAG_TYPES",
    "FRAGMENT_MASS_TOL_PPM",
    "INSTRUMENT_MASS_TOL_DA",
    "MODIFICATIONS",
    "MODIFICATION_NAMES",
    "SMILES_EQUIVALENCES",
    "VOCABULARY",
]
