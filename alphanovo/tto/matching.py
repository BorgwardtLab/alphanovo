"""PTM projection and validation for shared FASTA candidates."""

from dataclasses import dataclass

import torch
from alphabase.constants.atom import MASS_ISOTOPE

from alphanovo.dataset.dataset import decoder_position_count
from alphanovo.fasta import MatchCandidate
from alphanovo.tokenizers import Alphabet


@dataclass(frozen=True)
class ProjectedLabel:
    """Reference peptide and compatible projected modifications."""

    sequence: str
    mods: str
    mod_sites: str


def _terminal_mod_base_residue(mod: str) -> str | None:
    location = mod.split("@", 1)[1] if "@" in mod else ""
    if "^" not in location:
        return None
    return location.split("^", 1)[0]


def _terminal_site_map(candidate: MatchCandidate, site: int) -> tuple[int, int] | None:
    if not candidate.position_map:
        return None
    predicted_index = 0 if site == 0 else len(candidate.position_map) - 1
    reference_index = candidate.position_map[predicted_index]
    expected_reference_index = 0 if site == 0 else len(candidate.reference) - 1
    if reference_index is None or reference_index != expected_reference_index:
        return None
    return predicted_index, reference_index


def project_modifications(
    prediction: str,
    candidate: MatchCandidate,
    mods: str,
    mod_sites: str,
) -> ProjectedLabel:
    """Project PTMs using the shared predicted-to-reference position map.

    PTMs on replaced residues and unresolved anchor-bag positions are dropped.
    Downstream sites are shifted by the candidate's explicit position map.
    """
    if not mods:
        return ProjectedLabel(candidate.reference, "", "")

    projected_mods: list[str] = []
    projected_sites: list[str] = []
    for mod, raw_site in zip(mods.split(";"), mod_sites.split(";"), strict=True):
        site = int(raw_site)
        if site <= 0:
            base_residue = _terminal_mod_base_residue(mod)
            if base_residue is None:
                projected_mods.append(mod)
                projected_sites.append(raw_site)
                continue
            mapped = _terminal_site_map(candidate, site)
            if mapped is None:
                continue
            predicted_index, reference_index = mapped
            if prediction[predicted_index] != candidate.reference[reference_index]:
                continue
            projected_mods.append(mod)
            projected_sites.append(raw_site)
            continue

        predicted_index = site - 1
        if predicted_index >= len(candidate.position_map):
            continue
        reference_index = candidate.position_map[predicted_index]
        if reference_index is None or reference_index >= len(candidate.reference):
            continue
        if prediction[predicted_index] != candidate.reference[reference_index]:
            continue
        projected_mods.append(mod)
        projected_sites.append(str(reference_index + 1))

    return ProjectedLabel(candidate.reference, ";".join(projected_mods), ";".join(projected_sites))


def validate_projected_label(  # noqa: PLR0913
    label: ProjectedLabel,
    alphabet: Alphabet,
    precursor_mz: float,
    charge: int,
    *,
    precursor_mass_tol: float,
    isotope_error_range: tuple[int, int],
    max_length: int,
) -> bool:
    """Validate decoder length and reconstructed precursor mass."""
    if decoder_position_count(alphabet, label.sequence, label.mods, label.mod_sites) > max_length + 2:
        return False
    encoded = alphabet.encode(label.sequence, label.mods, label.mod_sites)
    tokens = torch.tensor([encoded], dtype=torch.long)
    calc_mz = float(alphabet.calc_mass_batch_from_tokens(tokens, torch.tensor([charge])).item())
    for isotope in range(isotope_error_range[0], isotope_error_range[1] + 1):
        target_mz = precursor_mz - isotope * MASS_ISOTOPE / charge
        if abs((calc_mz - target_mz) / precursor_mz * 1e6) <= precursor_mass_tol:
            return True
    return False
