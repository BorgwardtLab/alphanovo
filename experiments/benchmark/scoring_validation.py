"""Independent checks of annotated reference chemistry for benchmark audits."""

import math
from collections import defaultdict
from collections.abc import Sequence

import numpy as np
from alphabase.constants.aa import AA_ASCII_MASS
from alphabase.constants.modification import MOD_DF


def _validate_site(sequence: str, name: str, site: int) -> int:
    location = name.split("@", 1)[1]
    residue = location.split("^", 1)[0]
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
        Residue masses with site-local deltas summed, plus terminal deltas.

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
    for name, text_site in zip(names, sites, strict=True):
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
        if site > 0:
            masses[site - 1] += math.fsum(values)
    nterm = math.fsum(shifts[0])
    cterm = math.fsum(shifts[-1])
    return ([nterm] if nterm else []) + masses + ([cterm] if cterm else [])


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
