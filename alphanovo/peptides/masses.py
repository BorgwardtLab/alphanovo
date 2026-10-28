"""Chemical reference masses independent of any model vocabulary."""

import numpy as np
from alphabase.constants.aa import calc_AA_masses
from alphabase.constants.modification import calc_modification_mass
from alphabase.peptide.mass_calc import calc_diff_modification_mass

from alphanovo.constants.constants import MODIFICATION_ALIASES
from alphanovo.peptides.annotations import _parse_mass_delta, peptide_annotations


def reference_residue_masses(sequence: str, mods: str = "", sites: str = "") -> np.ndarray:
    """Calculate float64 residue masses, adding every supplied delta at its site.

    Parameters
    ----------
    sequence : str
        Unmodified residue sequence.
    mods, sites : str
        Semicolon-separated AlphaBase annotations and corresponding sites.

    Returns
    -------
    numpy.ndarray
        One float64 mass per residue. Terminal deltas are folded into the
        adjacent residue by AlphaBase. The global modification registry is unchanged.

    Raises
    ------
    ValueError
        If residues, annotation chemistry, or sites cannot be resolved.
    """
    if not sequence or any(aa not in "ACDEFGHIKLMNPQRSTVWYUO" for aa in sequence):
        raise ValueError(f"Unresolved reference residue sequence {sequence!r}")
    annotations = peptide_annotations(sequence, mods, sites)
    names, name_sites, mass_deltas, mass_delta_sites = [], [], [], []
    for name, site in annotations:
        mass_delta = _parse_mass_delta(name)
        if mass_delta is None:
            names.append(MODIFICATION_ALIASES.get(name, name))
            name_sites.append(site)
        else:
            mass_deltas.append(mass_delta)
            mass_delta_sites.append(site)
    masses = np.asarray(calc_AA_masses(sequence), dtype=np.float64)
    masses = masses + calc_modification_mass(len(sequence), names, name_sites)
    masses += calc_diff_modification_mass(len(sequence), mass_deltas, mass_delta_sites)
    if not np.isfinite(masses).all() or (masses <= 0).any():
        raise ValueError(f"Unresolved reference masses for {sequence!r}, mods={mods!r}, sites={sites!r}")
    return masses
