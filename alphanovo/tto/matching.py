"""FASTA-backed pseudo-label matching and PTM projection."""

from dataclasses import asdict, dataclass
from typing import Literal

import torch
from alphabase.constants.atom import MASS_ISOTOPE

from alphanovo.dataset.dataset import decoder_position_count
from alphanovo.tokenizers import Alphabet
from alphanovo.utils.anchor_bag_matcher import normalize_il
from alphanovo.utils.mass_equivalent import build_swap_table


@dataclass(frozen=True)
class ResidueTransformation:
    """One mass-equivalent replacement from prediction to reference."""

    predicted_start: int
    predicted_end: int
    reference_start: int
    reference_end: int
    predicted_residues: str
    reference_residues: str


@dataclass(frozen=True)
class ProteinOccurrence:
    """Location of a resolved reference peptide."""

    protein_id: str
    start: int
    end: int


@dataclass(frozen=True)
class FastaMatchRecord:
    """Unambiguous FASTA match for one prediction."""

    prediction: str
    reference: str
    match_type: Literal["exact", "il_normalized", "mass_equivalent"]
    occurrences: tuple[ProteinOccurrence, ...]
    transformation: ResidueTransformation | None = None

    def to_dict(self) -> dict:
        """Serialize the record for JSON artifacts."""
        return asdict(self)


@dataclass(frozen=True)
class ProjectedLabel:
    """Reference peptide and compatible projected modifications."""

    sequence: str
    mods: str
    mod_sites: str


def _find_occurrences(query: str, fasta: dict[str, str], *, normalize: bool) -> list[tuple[str, str, int, int]]:
    needle = normalize_il(query) if normalize else query
    found: list[tuple[str, str, int, int]] = []
    for protein_id, sequence in sorted(fasta.items()):
        haystack = normalize_il(sequence) if normalize else sequence
        start = haystack.find(needle)
        while start >= 0:
            end = start + len(needle)
            found.append((sequence[start:end], protein_id, start, end))
            start = haystack.find(needle, start + 1)
    return found


def _resolve(
    prediction: str,
    candidates: list[tuple[str, str, int, int]],
    match_type: Literal["exact", "il_normalized", "mass_equivalent"],
    transformation: ResidueTransformation | None = None,
) -> FastaMatchRecord | None:
    references = {candidate[0] for candidate in candidates}
    if len(references) != 1:
        return None
    reference = references.pop()
    occurrences = tuple(
        ProteinOccurrence(protein_id, start, end)
        for _reference, protein_id, start, end in sorted(candidates, key=lambda item: (item[1], item[2]))
    )
    return FastaMatchRecord(prediction, reference, match_type, occurrences, transformation)


def match_prediction(prediction: str, fasta: dict[str, str]) -> FastaMatchRecord | None:
    """Resolve exact, I/L-normalized, or one mass-equivalent FASTA matches.

    Multiple occurrences of the same reference sequence are retained. Matches
    resolving to multiple distinct reference strings are rejected.
    """
    exact = _find_occurrences(prediction, fasta, normalize=False)
    il_matches = _find_occurrences(prediction, fasta, normalize=True)
    if len({candidate[0] for candidate in il_matches}) > 1:
        return None
    if exact:
        return _resolve(prediction, exact, "exact")
    if il_matches:
        return _resolve(prediction, il_matches, "il_normalized")

    normalized_prediction = normalize_il(prediction)
    resolved: list[tuple[str, str, int, int, ResidueTransformation]] = []
    for source, replacement in build_swap_table():
        for start in range(len(normalized_prediction) - len(source) + 1):
            if normalized_prediction[start : start + len(source)] != source:
                continue
            variant = normalized_prediction[:start] + replacement + normalized_prediction[start + len(source) :]
            transformation = ResidueTransformation(
                predicted_start=start,
                predicted_end=start + len(source),
                reference_start=start,
                reference_end=start + len(replacement),
                predicted_residues=prediction[start : start + len(source)],
                reference_residues=replacement,
            )
            for reference, protein_id, ref_start, ref_end in _find_occurrences(variant, fasta, normalize=True):
                resolved.append((reference, protein_id, ref_start, ref_end, transformation))

    references = {item[0] for item in resolved}
    transformations = {
        (
            item[4].predicted_start,
            item[4].predicted_end,
            item[4].reference_start,
            item[4].reference_end,
            item[4].predicted_residues,
            item[4].reference_residues,
        )
        for item in resolved
    }
    if len(references) != 1 or len(transformations) != 1:
        return None
    transformation = resolved[0][4]
    candidates = [(reference, protein_id, start, end) for reference, protein_id, start, end, _ in resolved]
    return _resolve(prediction, candidates, "mass_equivalent", transformation)


def match_predictions(predictions: list[str], fasta: dict[str, str]) -> list[FastaMatchRecord]:
    """Return unambiguous records in input order."""
    return [record for prediction in predictions if (record := match_prediction(prediction, fasta)) is not None]


def _terminal_mod_base_residue(mod: str) -> str | None:
    """Return the residue a terminal mod requires, or ``None`` if terminus-anchored.

    The alphabet encodes two kinds of terminal modification. Terminus-anchored mods
    (``Acetyl@Any_N-term``, ``Amidated@Any_C-term``, ``GG@Protein_N-term``) attach to
    the peptide's free terminus and carry mass equal to their delta alone, so they are
    valid regardless of which residue sits at the terminus. Residue-anchored terminal
    mods (``Gln->pyro-Glu@Q^Any_N-term``) transform a specific terminal residue and
    carry mass equal to their delta plus that residue's mass, so they are only valid
    when that residue is present. The two are distinguished by the ``<residue>^`` prefix
    on the location tag.
    """
    location = mod.split("@", 1)[1] if "@" in mod else ""
    if "^" not in location:
        return None
    return location.split("^", 1)[0]


def project_modifications(
    prediction: str,
    reference: str,
    mods: str,
    mod_sites: str,
    transformation: ResidueTransformation | None,
) -> ProjectedLabel:
    """Project PTMs on unchanged compatible residues onto a reference peptide."""
    if not mods:
        return ProjectedLabel(reference, "", "")

    projected_mods: list[str] = []
    projected_sites: list[str] = []
    for mod, raw_site in zip(mods.split(";"), mod_sites.split(";"), strict=True):
        site = int(raw_site)
        if site <= 0:
            base_residue = _terminal_mod_base_residue(mod)
            terminus = prediction[0 if site == 0 else -1] if prediction else ""
            reference_terminus = reference[0 if site == 0 else -1] if reference else ""
            terminus_unchanged = bool(terminus) and normalize_il(terminus) == normalize_il(reference_terminus)
            if base_residue is None or terminus_unchanged:
                projected_mods.append(mod)
                projected_sites.append(raw_site)
            continue

        index = site - 1
        if transformation is None:
            reference_index = index
        elif transformation.predicted_start <= index < transformation.predicted_end:
            relative = index - transformation.predicted_start
            if (
                len(transformation.predicted_residues) != len(transformation.reference_residues)
                or relative >= len(transformation.reference_residues)
                or prediction[index] != reference[transformation.reference_start + relative]
            ):
                continue
            reference_index = transformation.reference_start + relative
        elif index >= transformation.predicted_end:
            reference_index = index + (
                transformation.reference_end
                - transformation.reference_start
                - transformation.predicted_end
                + transformation.predicted_start
            )
        else:
            reference_index = index

        if reference_index >= len(reference) or prediction[index] != reference[reference_index]:
            continue
        projected_mods.append(mod)
        projected_sites.append(str(reference_index + 1))

    return ProjectedLabel(reference, ";".join(projected_mods), ";".join(projected_sites))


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
