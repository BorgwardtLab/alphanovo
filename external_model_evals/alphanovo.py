"""Adapt saved AlphaNovo tokens to shared benchmark peptide annotations.

Why have this adapter?
----------------------
AlphaNovo's modification tokens explicitly name their amino acid and attachment
site. ``[Oxidation@M]`` represents one oxidized methionine; a residue-specific
terminal token such as ``[Gln->pyro-Glu@Q^Any_N-term]`` also declares its terminal
restriction. Each modified residue occupies one decoder position. Generic
terminal tokens contribute a mass shift without adding a residue.

These self-contained tokens let native readers recover the residue and validate
its modification directly from the vocabulary. They avoid inferring attachment
from neighboring characters or identifying named chemistry from rounded masses.
The modified detokenized column simply joins these tokens: ``M[Oxidation@M]Y``
therefore means ``MMY``, with oxidation on the second methionine. A generic
suffix-modification parser would interpret a different peptide.

This adapter uses the exact saved alphabet to interpret IDs and configured
masses, preserves unknown emissions and invalid terminal placements for scoring,
and stops at the first EOS. It maps native predictions into the shared chemistry
representation so the benchmark can apply the same matching rules to every model.

Examples
--------
Inputs are native token names converted to IDs through the saved alphabet.
Outputs contain the backbone, modification annotations, and their sites.

A modified token replaces one residue, even when the preceding residue is
the same amino acid:

>>> from alphanovo.tokenizers import Alphabet
>>> from external_model_evals.alphanovo import parse_alphanovo_prediction
>>> alphabet = Alphabet()
>>> tokens = ["M", "[Oxidation@M]", "Y"]
>>> parse_alphanovo_prediction([alphabet.tok_to_idx[token] for token in tokens], alphabet)
('MMY', ['Oxidation@M'], [2])

Generic terminal tokens add no residue and use sites zero and minus one:

>>> tokens = ["[Acetyl@Any_N-term]", "A", "[Amidated@Any_C-term]"]
>>> parse_alphanovo_prediction([alphabet.tok_to_idx[token] for token in tokens], alphabet)
('A', ['Acetyl@Any_N-term', 'Amidated@Any_C-term'], [0, -1])

A residue-specific terminal token supplies its residue and uses that residue's
one-based site:

>>> tokens = ["[Gln->pyro-Glu@Q^Any_N-term]", "A"]
>>> parse_alphanovo_prediction([alphabet.tok_to_idx[token] for token in tokens], alphabet)
('QA', ['Gln->pyro-Glu@Q^Any_N-term'], [1])

A misplaced terminal token stays unresolved rather than moving to the boundary:

>>> tokens = ["A", "[Acetyl@Any_N-term]", "A"]
>>> parse_alphanovo_prediction([alphabet.tok_to_idx[token] for token in tokens], alphabet)
('AA', ['Unresolved@Any_N-term'], [0])

Unknown and mask emissions retain their backbone positions. The unresolved
annotation is a scoring marker, not an assignment to the N-terminus:

>>> ids = [alphabet.tok_to_idx["M"], alphabet.unk_idx, alphabet.mask_idx, alphabet.tok_to_idx["Y"]]
>>> parse_alphanovo_prediction(ids, alphabet)
('M??Y', ['Unresolved@Any_N-term', 'Unresolved@Any_N-term'], [2, 3])

EOS stops interpretation, including validation of any trailing IDs:

>>> ids = [alphabet.cls_idx, alphabet.tok_to_idx["M"], alphabet.eos_idx, alphabet.vocab_size]
>>> parse_alphanovo_prediction(ids, alphabet)
('M', [], [])

An unknown named modification retains its saved mass as an explicit delta:

>>> custom = Alphabet(amino_acids=["M"], modifications={"[Custom@M]": 12.5}, smiles_equivalences={})
>>> parse_alphanovo_prediction([custom.tok_to_idx["[Custom@M]"]], custom)
('M', ['MassShift:+12.500000@M'], [1])
"""

import json
import math
from collections.abc import Iterator, Sequence
from functools import cache
from numbers import Integral
from pathlib import Path

from alphanovo.constants import AMINO_ACIDS, MODIFICATION_TERMINI
from alphanovo.tokenizers import Alphabet
from external_model_evals.peptide import (
    UNRESOLVED_MODIFICATION,
    _canonical_name,
    _canonical_reference_site,
    _canonicalize_reference_row,
    _modification_names,
    prediction_modification_masses,
)


def load_alphabet_contract(path: Path) -> Alphabet:
    """Load the ordered vocabulary and SMILES equivalences used by saved IDs.

    Parameters
    ----------
    path : pathlib.Path
        JSON contract containing ordered amino acids, modification delta masses,
        token names, and SMILES equivalences.

    Returns
    -------
    Alphabet
        Alphabet whose token indices match the saved prediction CSVs.

    Raises
    ------
    ValueError
        If the JSON is invalid, required fields are missing, or the declared
        tokens disagree with the ordered inputs.
    OSError
        If the contract cannot be read.
    """
    payload = json.loads(Path(path).read_text())
    required = {"amino_acids", "modifications", "smiles_equivalences", "tokens"}
    missing = required - set(payload)
    if missing:
        raise ValueError(f"alphabet contract is missing fields: {sorted(missing)}")
    alphabet = Alphabet(
        amino_acids=payload["amino_acids"],
        modifications=payload["modifications"],
        smiles_equivalences=payload["smiles_equivalences"],
    )
    if alphabet.tokens != payload["tokens"]:
        raise ValueError("alphabet contract tokens do not match its ordered inputs")
    return alphabet


@cache
def _default_alphanovo_alphabet() -> Alphabet:
    return Alphabet()


def _parse_modification_residue(token: str, alphabet: Alphabet) -> tuple[str, str, float]:
    """Read the named annotation, replaced residue, and unmodified residue mass."""
    if not (token.startswith("[") and token.endswith("]") and "@" in token):
        raise ValueError(f"Unsupported AlphaNovo alphabet token semantics: {token!r}")
    annotation = _canonical_name(token[1:-1])
    location = annotation.rsplit("@", 1)[1]
    if location in MODIFICATION_TERMINI:
        return annotation, "", 0.0
    residue, separator, terminal = location.partition("^")
    if residue not in AMINO_ACIDS or (separator and terminal not in MODIFICATION_TERMINI):
        raise ValueError(f"Unsupported AlphaNovo alphabet modification location: {token!r}")
    if residue not in alphabet.tok_to_idx:
        raise ValueError(f"AlphaNovo alphabet modification references unknown residue: {token}")
    residue_mass = float(alphabet.idx_to_mass[alphabet.tok_to_idx[residue]])
    return annotation, residue, residue_mass


def _expected_modification_token_mass(token: str, annotation: str, residue_mass: float) -> float | None:
    """Look up the full token mass, or return None for an unknown modification."""
    default = _default_alphanovo_alphabet()
    if token in default.tok_to_idx:
        return float(default.idx_to_mass[default.tok_to_idx[token]])
    known_shift = prediction_modification_masses().get(annotation.casefold())
    return None if known_shift is None else known_shift + residue_mass


def _validate_modification_token_mass(token: str, observed_mass: float, expected_mass: float | None) -> None:
    """Reject nonfinite masses and redefinitions of known modification masses."""
    if not math.isfinite(observed_mass):
        raise ValueError(f"Nonfinite AlphaNovo alphabet token mass: {token!r}")
    if expected_mass is not None and observed_mass != expected_mass:
        raise ValueError(
            f"AlphaNovo prediction token {token} mass differs from the evaluation ontology: "
            f"{observed_mass} != {expected_mass}"
        )


def _parse_modified_token(token: str, observed_mass: float, alphabet: Alphabet) -> tuple[str, str]:
    """Return a replacement residue and a named or exact mass-shift annotation."""
    annotation, residue, residue_mass = _parse_modification_residue(token, alphabet)
    expected_mass = _expected_modification_token_mass(token, annotation, residue_mass)
    _validate_modification_token_mass(token, observed_mass, expected_mass)
    if expected_mass is not None:
        return residue, _modification_names().get(annotation.casefold(), annotation)
    shift = observed_mass - residue_mass
    mass_text = f"{shift:+.6f}"
    if float(mass_text) != shift:
        mass_text = f"{shift:+.17g}"
    location = annotation.rsplit("@", 1)[1]
    return residue, f"MassShift:{mass_text}@{location}"


def _validate_prediction_token_id(token_id: int, alphabet: Alphabet) -> None:
    """Require an integer index present in the saved prediction alphabet."""
    if isinstance(token_id, bool) or not isinstance(token_id, Integral):
        raise TypeError(f"AlphaNovo prediction token index must be an integer: {token_id!r}")
    if token_id not in alphabet.idx_to_tok:
        raise ValueError(f"AlphaNovo prediction token index is outside its saved alphabet: {token_id}")


def _iter_prediction_residues_and_annotations(
    token_ids: Sequence[int], alphabet: Alphabet
) -> Iterator[tuple[str, str | None]]:
    """Yield residues and modifications in native emission order.

    Modified residue tokens replace their residue; generic terminal shifts add
    none. Unknown and mask IDs yield ``?`` with an unresolved annotation.
    Validate IDs as they are consumed, stopping at EOS without inspecting the
    remaining IDs. Invalid terminal placements retain their emission position.
    """
    for token_id in token_ids:
        _validate_prediction_token_id(token_id, alphabet)
        if token_id == alphabet.eos_idx:
            return
        if token_id in (alphabet.unk_idx, alphabet.mask_idx):
            yield "?", UNRESOLVED_MODIFICATION
            continue
        token = alphabet.idx_to_tok[token_id]
        if token in Alphabet.SPECIAL_TOKENS:
            continue
        if token in AMINO_ACIDS:
            yield token, None
            continue
        yield _parse_modified_token(token, float(alphabet.idx_to_mass[token_id]), alphabet)


def _mark_misplaced_terminal_modifications(
    sequence: str, annotations: list[str], sites: list[int], terminal_emission_positions: dict[int, int]
) -> None:
    """Mark terminal shifts emitted away from their required boundary unresolved."""
    for annotation_index, residues_before_token in terminal_emission_positions.items():
        expected_position = 0 if sites[annotation_index] == 0 else len(sequence)
        if not sequence or residues_before_token != expected_position:
            annotations[annotation_index] = UNRESOLVED_MODIFICATION


def _canonicalize_prediction_modifications(
    sequence: str, annotations: list[str], sites: list[int], terminal_emission_positions: dict[int, int]
) -> tuple[list[str], list[int]]:
    """Validate emitted sites and combine modifications at the same residue or terminus.

    ``terminal_emission_positions`` maps an annotation index to the number of
    residues preceding its generic terminal token. This distinguishes a terminal
    label from a token actually emitted at that boundary. Invalid placements
    become unresolved annotations without removing residues or modifications.
    Group and order annotations only when every emitted modification resolves.
    """
    assert len(annotations) == len(sites)
    assert all(0 <= index < len(annotations) for index in terminal_emission_positions)
    _mark_misplaced_terminal_modifications(sequence, annotations, sites, terminal_emission_positions)
    for index, (annotation, site) in enumerate(zip(annotations, sites, strict=True)):
        if annotation == UNRESOLVED_MODIFICATION:
            continue
        try:
            sites[index] = _canonical_reference_site(sequence, annotation, site)
        except ValueError:
            # Token semantics are valid; placement must not erase an emission.
            annotations[index] = UNRESOLVED_MODIFICATION
    if annotations and UNRESOLVED_MODIFICATION not in annotations:
        modifications, positions = _canonicalize_reference_row(
            sequence, ";".join(annotations), ";".join(map(str, sites))
        )
        annotations = modifications.split(";") if modifications else []
        sites = list(map(int, positions.split(";"))) if positions else []
    return annotations, sites


def parse_alphanovo_prediction(token_ids: Sequence[int], alphabet: Alphabet) -> tuple[str, list[str], list[int]]:
    """Return native backbone, canonical modifications and positional annotations.

    Parameters
    ----------
    token_ids : collections.abc.Sequence[int]
        Native prediction IDs in emission order. The first EOS ends the peptide;
        subsequent IDs are outside the emitted sequence.
    alphabet : Alphabet
        Saved prediction alphabet, including its ordered vocabulary and aliases.

    Returns
    -------
    tuple[str, list[str], list[int]]
        Backbone, canonical modification annotations, and one-based residue
        sites. Generic N/C-terminal sites are zero/minus one. Unknown and mask
        emissions retain '?' positions and unresolved annotations; misplaced
        terminal tokens also remain unresolved. Only native framing is removed.

    Raises
    ------
    TypeError
        If an emitted ID is not an integer.
    ValueError
        If an emitted ID lies outside the saved alphabet, a token has unsupported
        semantics or a nonfinite mass, or a named token mass disagrees with the
        shared evaluation ontology.
    """
    residues: list[str] = []
    annotations: list[str] = []
    sites: list[int] = []
    terminal_emission_positions: dict[int, int] = {}
    for residue, annotation in _iter_prediction_residues_and_annotations(token_ids, alphabet):
        if residue:
            residues.append(residue)
        if annotation is None:
            continue
        site = len(residues)
        if not residue:
            site = 0 if annotation.endswith("N-term") else -1
            terminal_emission_positions[len(annotations)] = len(residues)
        annotations.append(annotation)
        sites.append(site)
    sequence = "".join(residues)
    annotations, sites = _canonicalize_prediction_modifications(
        sequence, annotations, sites, terminal_emission_positions
    )
    return sequence, annotations, sites
