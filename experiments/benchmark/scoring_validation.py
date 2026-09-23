"""Independent annotated-chemistry and full-peptide mass checks for audits.

This oracle does not import the production tokenizer, mass view, or NOVOR
matcher. It reconstructs annotated residue masses from the ontology and checks
the full-match invariant directly, rather than duplicating the greedy matcher.
Mass-equivalence is not proof of chemical identity or modification identity.
"""

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.modification import MOD_DF

ORACLE_IDENTITY = "annotated-residue-masses/full-novor-invariant-v2"


def _validate_site(sequence: str, name: str, site: int) -> int:  # noqa: C901 - validate distinct chemical terminal constraints
    if "@" not in name:
        raise ValueError(f"unresolved reference modification location: {name}")
    location = name.rsplit("@", 1)[1]
    residue = location.split("^", 1)[0]
    if "^" in location and not location.endswith(("N-term", "C-term")):
        raise ValueError(f"unresolved reference modification location: {name}")
    if len(residue) == 1:
        if site == 0 and "^" in location and "N-term" in location:
            site = 1
        elif site == -1 and "^" in location and "C-term" in location:
            site = len(sequence)
        if not 1 <= site <= len(sequence) or sequence[site - 1] != residue:
            raise ValueError(f"reference modification location mismatch: {name} at {site}")
        if ("N-term" in location and site != 1) or ("C-term" in location and site != len(sequence)):
            raise ValueError(f"nonterminal reference modification: {name} at {site}")
    elif "N-term" in location:
        if site != 0:
            raise ValueError(f"reference N-terminal modification at {site}")
    elif "C-term" in location:
        if site != -1:
            raise ValueError(f"reference C-terminal modification at {site}")
    else:
        raise ValueError(f"unresolved reference modification location: {name}")
    return site


def annotation_masses(sequence: str, mods: str, mod_sites: str) -> list[float]:
    """Reconstruct reference masses directly, without the scoring tokenizer.

    Parameters
    ----------
    sequence, mods, mod_sites : str
        HDF backbone, semicolon-delimited modification names and positions.

    Returns
    -------
    list[float]
        Residue masses with site-local deltas summed. Generic N/C-terminal
        shifts fold into the first/last residue; they are not extra residues.

    Raises
    ------
    ValueError
        If the annotations cannot be resolved without losing information.
    """
    names = mods.split(";") if mods else []
    sites = mod_sites.split(";") if mod_sites else []
    if not sequence or not sequence.isascii() or len(names) != len(sites):
        raise ValueError("reference sequence or modification positions are invalid")
    masses = [float(AA_ASCII_MASS[ord(residue)]) for residue in sequence]
    if any(not math.isfinite(mass) or mass <= 0 for mass in masses):
        raise ValueError("reference contains an invalid residue")
    shifts: dict[int, list[float]] = defaultdict(list)
    for declared_name, text_site in zip(names, sites, strict=True):
        # Genuine ontology alias, not a nearest-mass substitution.
        name = declared_name
        if name.startswith("GlyGly@"):
            name = "GG@" + name.split("@", 1)[1]
        if name.startswith("MassShift:") and "@" in name:
            mass = float(name.split("@", 1)[0].removeprefix("MassShift:"))
        elif name in MOD_DF.index:
            mass = float(MOD_DF.at[name, "mass"])
        else:
            raise ValueError(f"unresolved reference modification: {name}")
        site = _validate_site(sequence, name, int(text_site))
        if not math.isfinite(mass):
            raise ValueError(f"nonfinite reference modification: {name}")
        shifts[site].append(mass)
    for site, values in shifts.items():
        index = 0 if site == 0 else (-1 if site == -1 else site - 1)
        masses[index] += math.fsum(values)
    return masses


def independent_mass_peptide_match(
    target: Sequence[float],
    prediction: Sequence[float],
    *,
    cum_mass_threshold: float = 0.5,
    ind_mass_threshold: float = 0.1,
) -> bool:
    """Check the full-match invariant independently of greedy NOVOR alignment.

    A full match needs equal nonzero lengths and a match for every residue.
    Thus no alignment step can skip a residue: corresponding individual masses
    and every corresponding prefix must lie strictly inside their tolerances.
    Unlike partial-AA matching, this can be checked without an alignment loop.
    Unresolved/nonfinite masses and empty predictions never match.
    """
    if len(target) == 0 or len(target) != len(prediction):
        return False
    left = np.asarray(target, dtype=np.float64)
    right = np.asarray(prediction, dtype=np.float64)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return False
    return bool(
        np.all(np.abs(left - right) < ind_mass_threshold)
        and np.all(np.abs(np.cumsum(left) - np.cumsum(right)) < cum_mass_threshold)
    )


def validate_mass_rows(expected: Sequence[Sequence[float]], observed: Sequence[Sequence[float]]) -> int:
    """Require scored reference masses to preserve original annotated chemistry.

    Parameters
    ----------
    expected, observed : collections.abc.Sequence
        Independently reconstructed and tokenized mass rows in spectrum order.

    Returns
    -------
    int
        Number of fully checked reference rows.

    Raises
    ------
    ValueError
        If any mass, position, or spectrum disappears or changes.
    """
    if len(expected) != len(observed):
        raise ValueError("reference mass row count mismatch")
    for index, (left, right) in enumerate(zip(expected, observed, strict=True)):
        if len(left) != len(right) or not np.allclose(left, right, rtol=0, atol=0.001, equal_nan=False):
            raise ValueError(f"reference mass mismatch at row {index}: annotated={list(left)}, scored={list(right)}")
    return len(expected)
