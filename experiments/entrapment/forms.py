"""Modification forms of appended peptides, reference forms and their shuffled controls.

A form is one peptide's modifications as sorted ``(site, name)`` pairs; tables store it in the
AlphaBase ``sequence``, ``mods`` and ``mod_sites`` columns. A shuffled control carries the forms
of its parent, each modification moved with its residue.
"""

from collections import defaultdict
from pathlib import Path

import pandas as pd
from loguru import logger

from alphanovo.cli.dia_search import diann_library_accession
from alphanovo.peptides import peptide_annotations
from alphanovo.tokenizers.tokenizers import Alphabet, decode_prediction_form, encode_predictions
from alphanovo.utils.data import PREDICTION_COLUMN_PEPTIDE_MODIFIED, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED
from alphanovo.utils.mass_equivalent import move_form, requires_n_terminus
from alphanovo.utils.peptides import normalize_peptide_sequence
from scripts.dia_search.peptide_inputs import FORM_COLUMNS

FORMS_NAME = "appended_forms.tsv"
REFERENCE_FORM_PAIRS_NAME = "reference_form_pairs.tsv"
REFERENCE_FORM_CONTROL_TAG = "entrap_reference_form"
PAIR_SIDES = ("target", "control")
ALPHABET = Alphabet()


def predicted_forms(prediction_paths: list[Path], sequences: set[str]) -> dict[str, set[tuple[tuple[int, str], ...]]]:
    """Collect the union of predicted modification forms using the requested FASTA spellings.

    Forms are parsed from the exported token names, so checkpoints with a different token order
    read the same way.

    Parameters
    ----------
    prediction_paths : list[Path]
        Selected prediction tables containing the candidate observations.
    sequences : set[str]
        Literal FASTA sequences, unique after I/L normalization.

    Returns
    -------
    dict
        Distinct modification forms keyed by literal FASTA sequence.
    """
    targets = {normalize_peptide_sequence(sequence): sequence for sequence in sequences}
    columns = [PREDICTION_COLUMN_PEPTIDE_MODIFIED, PREDICTION_COLUMN_PEPTIDE_UNMODIFIED]
    forms = defaultdict(set)
    for path in prediction_paths:
        frame = pd.read_csv(path, usecols=columns, keep_default_na=False, na_values=[""]).dropna()
        normalized = frame[PREDICTION_COLUMN_PEPTIDE_UNMODIFIED].map(normalize_peptide_sequence)
        selected = normalized.isin(targets)
        encoded = encode_predictions(frame.loc[selected, PREDICTION_COLUMN_PEPTIDE_MODIFIED], ALPHABET)
        for sequence, tokens in zip(normalized[selected], encoded, strict=True):
            parsed, modifications = decode_prediction_form(tokens, ALPHABET)
            if normalize_peptide_sequence(parsed) != sequence:
                raise ValueError(f"Prediction spells {parsed} but declares {sequence} in {path}")
            forms[targets[sequence]].add(modifications)
    missing = sequences - forms.keys()
    if missing:
        raise ValueError(f"{len(missing)} sequences lack a prediction, e.g. {sorted(missing)[:5]}")
    return dict(forms)


def transfer_forms(
    parent: str, shuffle: str, forms: set[tuple[tuple[int, str], ...]]
) -> set[tuple[tuple[int, str], ...]]:
    """Move each modification of a parent's forms with its residue into the shuffle.

    The shuffle permutes every residue but the C-terminal one, and the modifications move as
    :func:`alphanovo.utils.mass_equivalent.move_form` places them.
    A modification that requires the N-terminus moves only if the shuffle kept its residue first.

    Parameters
    ----------
    parent, shuffle : str
        I/L-normalized parent and shuffled sequences.
    forms : set[tuple[tuple[int, str], ...]]
        Parent forms as returned by :func:`predicted_forms`.

    Returns
    -------
    set[tuple[tuple[int, str], ...]]
        Forms of the shuffled sequence.

    Example
    -------
    >>> from experiments.entrapment.forms import transfer_forms
    >>> transfer_forms("MAMSK", "SMAMK", {((1, "Oxidation@M"), (4, "Phospho@S"))})
    {((1, 'Phospho@S'), (2, 'Oxidation@M'))}
    >>> transfer_forms("QAMSK", "QMSAK", {((1, "Gln->pyro-Glu@Q^Any_N-term"), (3, "Oxidation@M"))})
    {((1, 'Gln->pyro-Glu@Q^Any_N-term'), (2, 'Oxidation@M'))}
    """
    if sorted(parent[:-1]) != sorted(shuffle[:-1]) or parent[-1] != shuffle[-1]:
        raise ValueError(f"{shuffle} is not a C-terminus-preserving shuffle of {parent}")
    for form in forms:
        for _, name in form:
            if requires_n_terminus(name) and shuffle[0] != parent[0]:
                raise ValueError(f"{name} on {parent} depends on its N-terminal position and cannot move")
    return {move_form(parent, shuffle, form) for form in forms}


def parse_form(sequence: str, mods: str, mod_sites: str) -> tuple[tuple[int, str], ...]:
    """Read AlphaBase ``mods`` and ``mod_sites`` as the ``(site, name)`` form that :func:`form_rows` writes."""
    return tuple(sorted((site, name) for name, site in peptide_annotations(sequence, mods, mod_sites)))


def form_rows(fasta_sequence: dict[str, str], forms: dict[str, set[tuple[tuple[int, str], ...]]]) -> list[dict]:
    """Write one record per peptide form with its panel side and AlphaBase modification sites."""
    return [
        dict(zip([*FORM_COLUMNS, "side"], [*_form_values(sequence, form), side], strict=True))
        for sequence, side in fasta_sequence.items()
        for form in sorted(forms[sequence])
    ]


def _form_values(sequence: str, form: tuple[tuple[int, str], ...]) -> list[str]:
    return [sequence, ";".join(name for _, name in form), ";".join(str(site) for site, _ in form)]


def side_forms(pairs: pd.DataFrame, side: str) -> pd.DataFrame:
    """Return one side of a form-pairs table under the plain ``sequence``, ``mods`` and ``mod_sites`` columns."""
    return pairs[[f"{side}_{column}" for column in FORM_COLUMNS]].set_axis(FORM_COLUMNS, axis=1)


def searchable_forms(forms: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split forms into those DIA-NN can search and those with a modification it cannot.

    DIA-NN can search a modification to which AlphaBase assigns a UniMod accession
    (:func:`alphanovo.cli.dia_search.diann_library_accession`). Excluded forms are logged as a
    warning, by modification.

    Parameters
    ----------
    forms : pandas.DataFrame
        Forms with ``sequence``, ``mods``, ``mod_sites`` and ``side``, as :func:`form_rows` writes them.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Searchable forms, and the appended sequences (``sequence``, ``side``) left with none.
    """
    names = forms["mods"].str.split(";").explode()
    names = names[names.ne("")]
    unsupported = names[names.map(diann_library_accession).isna()]
    kept = forms.drop(index=unsupported.index.unique())
    sides = forms[["sequence", "side"]].drop_duplicates()
    unsearchable = sides.loc[~sides["sequence"].isin(kept["sequence"])].reset_index(drop=True)
    if not unsupported.empty:
        counts = ", ".join(f"{name} ({count:,})" for name, count in unsupported.value_counts().items())
        logger.warning(
            "Excluded {:,} forms with modifications DIA-NN cannot search, leaving {:,} sequences without a form: {}",
            len(forms) - len(kept),
            len(unsearchable),
            counts,
        )
    return kept.reset_index(drop=True), unsearchable


def reference_form_targets(path: Path, min_length: int, max_length: int) -> dict[str, set[tuple[tuple[int, str], ...]]]:
    """Collect the reference forms within the library length bounds by I/L-normalized spelling.

    Parameters
    ----------
    path : pathlib.Path
        ``extended.reference_forms.tsv`` written by ``extend_fasta``, in AlphaBase notation.
    min_length, max_length : int
        Library peptide-length bounds.

    Returns
    -------
    dict[str, set[tuple[tuple[int, str], ...]]]
        Modification sets keyed by normalized spelling. Spellings that differ only by I and L
        share one target with the union of their forms.
    """
    table = pd.read_csv(path, sep="\t", usecols=FORM_COLUMNS, dtype=str, keep_default_na=False)
    forms = defaultdict(set)
    for row in table.itertuples(index=False):
        if min_length <= len(row.sequence) <= max_length:
            forms[normalize_peptide_sequence(row.sequence)].add(parse_form(row.sequence, row.mods, row.mod_sites))
    return dict(forms)


def reference_form_pairs(
    pairs: list[tuple[str, str]], forms: dict[str, set[tuple[tuple[int, str], ...]]]
) -> pd.DataFrame:
    """List every reference form beside the form its control carries.

    Parameters
    ----------
    pairs : list[tuple[str, str]]
        Normalized reference spellings and their shuffles.
    forms : dict[str, set[tuple[tuple[int, str], ...]]]
        Reference forms by normalized spelling, as :func:`reference_form_targets` returns them.

    Returns
    -------
    pandas.DataFrame
        One row per form, with ``sequence``, ``mods`` and ``mod_sites`` of the target and of the
        control, each prefixed by its side. A form whose modifications cannot move into the shuffle
        leaves both sides.
    """
    rows = [
        _form_values(target, form) + _form_values(control, moved)
        for target, control in pairs
        for form in sorted(forms[target])
        for moved in transfer_forms(target, control, {form})
    ]
    return pd.DataFrame(rows, columns=[f"{side}_{column}" for side in PAIR_SIDES for column in FORM_COLUMNS])


def write_reference_form_pairs(
    output_dir: Path, pairs: list[tuple[str, str]], forms: dict[str, set[tuple[tuple[int, str], ...]]]
) -> pd.DataFrame:
    """Write the reference form pairs and return the distinct control forms."""
    table = reference_form_pairs(pairs, forms)
    table.to_csv(output_dir / REFERENCE_FORM_PAIRS_NAME, sep="\t", index=False)
    logger.info("Wrote {} reference forms of {} pairs", len(table), len(pairs))
    return side_forms(table, "control").drop_duplicates()
