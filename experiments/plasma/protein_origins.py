"""Classify DIA-NN protein assignments in the plasma searches by biological origin."""

from dataclasses import dataclass

import pandas as pd

from alphanovo.entrapment.estimators import classify_entrapment_proteins

CONTAMINANT_PREFIXES = ("crap", "cont_")


@dataclass
class BiologicalProteinIds:
    """Literal biological identifiers from one DIA-NN protein assignment."""

    alphanovo: set[str]
    contaminants: set[str]
    reference: set[str]
    origin_missing: bool


def classify_biological_protein_ids(value: object) -> BiologicalProteinIds:
    """Group a DIA-NN assignment by case-insensitive markers, preserving identifier spelling.

    Parameters
    ----------
    value : str or missing
        Semicolon-delimited Protein.Ids from one report observation.

    Returns
    -------
    BiologicalProteinIds
        AlphaNovo, contaminant and reference identifiers, excluding entrapment controls.
        An empty or missing assignment is marked as having a missing origin.
    """
    if not isinstance(value, str):
        if pd.isna(value):
            return BiologicalProteinIds(set(), set(), set(), origin_missing=True)
        raise TypeError("DIA-NN Protein.Ids must contain strings or missing values")
    identifiers = {identifier.strip() for identifier in value.split(";")} - {""}
    biological = BiologicalProteinIds(set(), set(), set(), origin_missing=not identifiers)
    for identifier in identifiers:
        is_entrapment, is_target, _ = classify_entrapment_proteins(identifier.lower())
        if is_entrapment:
            continue
        if is_target:
            biological.alphanovo.add(identifier)
        if identifier.lower().startswith(CONTAMINANT_PREFIXES):
            biological.contaminants.add(identifier)
        elif not is_target:
            biological.reference.add(identifier)
    return biological


def split_entrapment_observations(frame: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Separate observations assigned only to entrapment controls.

    Parameters
    ----------
    frame : pandas.DataFrame
        Report observations containing ``Protein.Ids``. Apply confidence filters
        before calling this function when counting accepted exclusions.

    Returns
    -------
    tuple[pandas.DataFrame, pandas.DataFrame]
        Biological or unknown-origin observations, then control-only observations.
        Mixed biological/control assignments, empty identifiers, original columns,
        duplicate observations and index labels are retained. Identifier matching
        ignores case and surrounding whitespace.
    """
    classifications = {}
    for value in frame["Protein.Ids"].dropna().unique():
        ids = classify_biological_protein_ids(value)
        classifications[value] = not (ids.origin_missing or ids.reference or ids.contaminants or ids.alphanovo)
    control_only = frame["Protein.Ids"].map(classifications).eq(other=True)
    return frame.loc[~control_only].copy(), frame.loc[control_only].copy()
