"""Classify reference-to-AlphaNovo sequence switches by their simplest chemical explanation."""

from collections import defaultdict
from collections.abc import Iterator
from functools import cache
from math import isclose

from alphabase.constants.modification import MOD_MASS

from alphanovo.utils.mass_equivalent import AA_MASS, build_swap_table, generate_variants
from alphanovo.utils.peptides import normalize_peptide_sequence

CATEGORIES = ("deamidation_only", "mass_equiv_or_ptm_isobaric", "distinct_sequence")
DEAMIDATION_EDITS = {("N", "D"), ("D", "N"), ("Q", "E"), ("E", "Q")}
# Use rounded Philosopher PTM mass annotations for identity and full-precision masses for chemistry.
ANNOTATION_TOLERANCE_DA = 0.0001
OXIDATION_DA = float(MOD_MASS["Oxidation@M"])
CAM_DA = float(MOD_MASS["Carbamidomethyl@C"])
OXYGEN_SUBSTITUTIONS = {
    light: heavy
    for light in AA_MASS
    for heavy in AA_MASS
    if isclose(AA_MASS[heavy] - AA_MASS[light], OXIDATION_DA, abs_tol=1e-8)
}


@cache
def _swap_tables() -> tuple[dict[str, tuple[str, ...]], dict[str, tuple[str, ...]]]:
    forward = build_swap_table()
    predecessors: defaultdict[str, list[str]] = defaultdict(list)
    for key, replacements in forward.items():
        for replacement in replacements:
            predecessors[replacement].append(key)
    return forward, {key: tuple(values) for key, values in predecessors.items()}


def _within_two_swaps(ref: str, ext: str) -> bool:
    if abs(len(ref) - len(ext)) > 2:
        return False
    forward, reverse = _swap_tables()
    successors = generate_variants(ext, forward)
    # A common intermediate is exactly a two-edge ext-to-ref path, including asymmetric D->N/E->Q.
    return ref in successors or not successors.isdisjoint(generate_variants(ref, reverse))


def _modified_residues(sequence: str, assignment: str) -> tuple[str, ...]:
    """Keep site and terminal annotations comparable across a one-residue insertion."""
    residues = ["^", *sequence, "$"]
    site_masses: defaultdict[int, list[str]] = defaultdict(list)
    for mod in assignment.split(",") if assignment else []:
        location, _, mass_text = mod.strip().partition("(")
        if location == "N-term":
            site = 0
        elif location == "C-term":
            site = len(residues) - 1
        else:
            site = int(location[:-1])
            if not 1 <= site <= len(sequence) or residues[site] != normalize_peptide_sequence(location[-1]):
                raise ValueError(f"Invalid modification site in {assignment!r} for {sequence!r}")
        mass = float(mass_text.removesuffix(")"))
        if residues[site] == "M" and isclose(mass, OXIDATION_DA, abs_tol=ANNOTATION_TOLERANCE_DA):
            tag = "ox"
        elif residues[site] == "C" and isclose(mass, CAM_DA, abs_tol=ANNOTATION_TOLERANCE_DA):
            tag = "cam"
        else:
            tag = str(mass)
        site_masses[site].append(tag)
    return tuple(residue + "".join(f"({m})" for m in sorted(site_masses[i])) for i, residue in enumerate(residues))


def _ptm_variants(residues: tuple[str, ...]) -> Iterator[tuple[str, ...]]:
    for site, residue in enumerate(residues):
        if residue == "M(ox)":
            for i, light in enumerate(residues):
                if light in OXYGEN_SUBSTITUTIONS:
                    variant = list(residues)
                    variant[site], variant[i] = "M", OXYGEN_SUBSTITUTIONS[light]
                    yield tuple(variant)
        if residue == "C(cam)" and isclose(AA_MASS["G"], CAM_DA, abs_tol=1e-8):
            for pair in (("C", "G"), ("G", "C")):
                yield residues[:site] + pair + residues[site + 1 :]


def classify_pair(sequence_ref: str, sequence_ext: str, mods_ref: str = "", mods_ext: str = "") -> str:
    """Classify one sequence-changing scan by the first matching explanation.

    Parameters
    ----------
    sequence_ref, sequence_ext : str
        Unmodified peptide assignments in the paired reference and extended searches.
    mods_ref, mods_ext : str
        Reported site-resolved FragPipe assigned modifications.

    Returns
    -------
    str
        Sequence-only deamidation signature, swap-table or PTM isobar, or distinct sequence.
        PTM checks allow an oxygen-equivalent substitution with oxidation on M, or
        carbamidomethyl-C versus CG/GC. All other residues and modifications must agree.
    """
    ref, ext = map(normalize_peptide_sequence, (sequence_ref, sequence_ext))
    if ref == ext:
        raise ValueError(f"Reassignment requires different I/L-normalized sequences: {ref}")
    if len(ref) == len(ext):
        edits = [(a, b) for a, b in zip(ref, ext, strict=True) if a != b]
        if len(edits) <= 2 and all(pair in DEAMIDATION_EDITS for pair in edits):
            return CATEGORIES[0]
    if _within_two_swaps(ref, ext):
        return CATEGORIES[1]
    if mods_ref != mods_ext:
        form_ref, form_ext = _modified_residues(ref, mods_ref), _modified_residues(ext, mods_ext)
        if form_ref in _ptm_variants(form_ext) or form_ext in _ptm_variants(form_ref):
            return CATEGORIES[1]
    return CATEGORIES[2]
