"""Interpret saved AlphaNovo token IDs without reparsing lossy display strings."""

import json
import math
from collections.abc import Iterator, Sequence
from functools import cache
from numbers import Integral
from pathlib import Path

from alphanovo.constants import AMINO_ACIDS
from alphanovo.tokenizers import Alphabet
from external_model_evals.peptide import (
    UNRESOLVED_MODIFICATION,
    _canonical_name,
    _canonical_reference_site,
    _canonicalize_reference_row,
    _modification_names,
    prediction_modification_masses,
)

ALPHABET_CONTRACT_SCHEMA_VERSION = 1
_FRAMING_TOKENS = frozenset({"<pad>", "<cls>", "<sep>"})
_UNRESOLVED_TOKENS = frozenset({"<unk>", "<mask>"})
_TERMINI = frozenset({"Any_N-term", "Protein_N-term", "Any_C-term", "Protein_C-term"})


def load_alphabet_contract(path: Path) -> Alphabet:
    """Load the ordered vocabulary and SMILES equivalences used by saved IDs.

    Parameters
    ----------
    path : pathlib.Path
        JSON contract containing the schema version, ordered amino acids,
        modification delta masses, token names, and SMILES equivalences.

    Returns
    -------
    Alphabet
        Alphabet whose token indices match the saved prediction CSVs.

    Raises
    ------
    ValueError
        If the JSON is invalid, the schema is unsupported, required fields are
        missing, or the declared tokens disagree with the ordered inputs.
    OSError
        If the contract cannot be read.
    """
    payload = json.loads(Path(path).read_text())
    if payload.get("schema_version") != ALPHABET_CONTRACT_SCHEMA_VERSION:
        raise ValueError(f"unsupported alphabet contract schema: {payload.get('schema_version')!r}")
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
def _default_alphabet() -> Alphabet:
    return Alphabet()


def _modified_token(token: str, observed_mass: float, alphabet: Alphabet) -> tuple[str, str]:
    """Resolve one native replacement token against the shared chemistry registry."""
    if not (token.startswith("[") and token.endswith("]") and "@" in token):
        raise ValueError(f"Unsupported AlphaNovo alphabet token semantics: {token!r}")
    annotation = _canonical_name(token[1:-1])
    location = annotation.rsplit("@", 1)[1]
    residue, separator, terminal = location.partition("^")
    if residue in AMINO_ACIDS and (not separator or terminal in _TERMINI):
        if residue not in alphabet.tok_to_idx:
            raise ValueError(f"AlphaNovo alphabet modification references unknown residue: {token}")
        residue_mass = float(alphabet.idx_to_mass[alphabet.tok_to_idx[residue]])
    elif location in _TERMINI:
        residue = ""
        residue_mass = 0.0
    else:
        raise ValueError(f"Unsupported AlphaNovo alphabet modification location: {token!r}")
    if not math.isfinite(observed_mass):
        raise ValueError(f"Nonfinite AlphaNovo alphabet token mass: {token!r}")
    default = _default_alphabet()
    if token in default.tok_to_idx:
        expected_mass = float(default.idx_to_mass[default.tok_to_idx[token]])
    else:
        known_shift = prediction_modification_masses().get(annotation.casefold())
        expected_mass = None if known_shift is None else known_shift + residue_mass
    if expected_mass is not None:
        if observed_mass != expected_mass:
            raise ValueError(
                f"AlphaNovo prediction token {token} mass differs from the evaluation ontology: "
                f"{observed_mass} != {expected_mass}"
            )
        annotation = _modification_names().get(annotation.casefold(), annotation)
    else:
        shift = observed_mass - residue_mass
        mass_text = f"{shift:+.6f}"
        if float(mass_text) != shift:
            mass_text = f"{shift:+.17g}"
        annotation = f"MassShift:{mass_text}@{location}"
    return residue, annotation


def _prediction_tokens(token_ids: Sequence[int], alphabet: Alphabet) -> Iterator[tuple[str, str | None]]:
    """Yield each emitted backbone residue and annotation in native token order.

    A modification token replaces its declared residue. Generic terminal tokens
    have no residue; unresolved emissions have a '?' residue and a NaN sentinel.
    Keeping this stream separate from canonical site grouping lets mass scoring
    preserve emitted token order, including invalid terminal placements.
    """
    for token_id in token_ids:
        if isinstance(token_id, bool) or not isinstance(token_id, Integral):
            raise TypeError(f"AlphaNovo prediction token index must be an integer: {token_id!r}")
        if token_id not in alphabet.idx_to_tok:
            raise ValueError(f"AlphaNovo prediction token index is outside its saved alphabet: {token_id}")
        if token_id == alphabet.eos_idx:
            return
        token = alphabet.idx_to_tok[token_id]
        if token in _FRAMING_TOKENS:
            continue
        if token in _UNRESOLVED_TOKENS:
            yield "?", UNRESOLVED_MODIFICATION
            continue
        if token in AMINO_ACIDS:
            yield token, None
            continue
        yield _modified_token(token, float(alphabet.idx_to_mass[token_id]), alphabet)


def _canonical_native_annotations(
    sequence: str, annotations: list[str], sites: list[int], terminal_positions: list[tuple[int, int]]
) -> tuple[list[str], list[int]]:
    """Keep invalid placement unresolved before grouping equivalent modifications."""
    for index, position in terminal_positions:
        if not sequence or (position != 0 if sites[index] == 0 else position != len(sequence)):
            annotations[index] = UNRESOLVED_MODIFICATION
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
    terminal_positions: list[tuple[int, int]] = []
    for residue, annotation in _prediction_tokens(token_ids, alphabet):
        if residue:
            residues.append(residue)
        if annotation is None:
            continue
        site = len(residues)
        if not residue:
            site = 0 if annotation.endswith("N-term") else -1
            terminal_positions.append((len(annotations), len(residues)))
        annotations.append(annotation)
        sites.append(site)
    sequence = "".join(residues)
    annotations, sites = _canonical_native_annotations(sequence, annotations, sites, terminal_positions)
    return sequence, annotations, sites
