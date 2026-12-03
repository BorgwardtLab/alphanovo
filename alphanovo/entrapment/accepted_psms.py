"""Reported-PSM acceptance, source credit and modification names shared by DDA searches, entrapment and Figure 5.

FragPipe writes one row per peptide-spectrum match to ``psm.tsv``. A row is
accepted when its reported ``Probability`` is at least ``ACCEPT_PROBABILITY``.
Its target proteins are the non-decoy accessions in ``Protein`` and
``Mapped Proteins``; the row is credited to AlphaNovo only when every target
protein is an appended ``a|`` entry, and to the reference otherwise. A search that
also appends shuffled controls splits the appended credit into candidate, control
and shared matches.
"""

import math
from collections.abc import Iterable, Iterator
from enum import StrEnum
from pathlib import Path

import pandas as pd
from alphabase.psm_reader.msfragger_reader import MSFraggerModificationTranslator

from alphanovo.constants import MODIFICATION_NAMES
from alphanovo.constants.search import ACCEPT_PROBABILITY, APPENDED_PREFIX, CONTROL_PREFIX, DECOY_PREFIX


def passes_percolator_probability(probability: str | float) -> bool:
    """Require the reported accepted-PSM probability used by DDA searches and entrapment.

    Parameters
    ----------
    probability : str or float
        ``Probability`` from the independently filtered Philosopher PSM report.

    Returns
    -------
    bool
        Whether the reported probability meets the inclusive acceptance threshold.

    Raises
    ------
    ValueError
        If the reported probability is missing, nonfinite or outside its domain.
    """
    value = float(probability)
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError(f"Invalid reported Percolator probability: {probability!r}")
    return value >= ACCEPT_PROBABILITY


def target_proteins(row: dict[str, str]) -> list[str]:
    """List the distinct non-decoy proteins of one FragPipe report row.

    Parameters
    ----------
    row : dict of str to str
        Report row with comma-separated ``Protein`` and ``Mapped Proteins``.

    Returns
    -------
    list of str
        Target accessions in report order, without descriptions.

    Example
    -------
    >>> from alphanovo.entrapment.accepted_psms import target_proteins
    >>> target_proteins({"Protein": "sp|P1|REF desc", "Mapped Proteins": "rev_sp|P2|X, a|alphanovo_1"})
    ['sp|P1|REF', 'a|alphanovo_1']
    """
    proteins = dict.fromkeys(
        part.strip().split()[0]
        for value in (row["Protein"], row["Mapped Proteins"])
        for part in (value or "").split(",")
        if part.strip()
    )
    return [protein for protein in proteins if not protein.startswith(DECOY_PREFIX)]


def read_target_rows(path: Path, columns: list[str]) -> pd.DataFrame:
    """Read FragPipe report columns, keeping the rows with a target protein.

    Parameters
    ----------
    path : pathlib.Path
        Tab-separated FragPipe report such as ``psm.tsv``, ``ion.tsv`` or ``peptide.tsv``.
    columns : list of str
        Report columns to read besides ``Protein`` and ``Mapped Proteins``.

    Returns
    -------
    pandas.DataFrame
        Rows with at least one target protein, with their accessions from :func:`target_proteins`
        in ``targets``.
    """
    frame = pd.read_csv(
        path,
        sep="\t",
        usecols=[*columns, "Protein", "Mapped Proteins"],
        keep_default_na=False,
        float_precision="round_trip",
    )
    frame["targets"] = [
        target_proteins({"Protein": protein, "Mapped Proteins": mapped})
        for protein, mapped in zip(frame["Protein"], frame["Mapped Proteins"], strict=True)
    ]
    return frame.loc[frame["targets"].map(bool)]


def iter_accepted_psms(
    reports: Iterable[str | Path], columns: Iterable[str]
) -> Iterator[tuple[dict[str, str], list[str]]]:
    """Read accepted target PSMs from FragPipe reports one row at a time.

    Parameters
    ----------
    reports : iterable of str or Path
        Independently filtered Philosopher PSM reports.
    columns : iterable of str
        Report columns to return besides those used for acceptance.

    Yields
    ------
    tuple of dict and list of str
        Report row and its non-decoy protein accessions. Rows must pass
        :func:`passes_percolator_probability` and have a target protein.
    """
    usecols = list(dict.fromkeys([*columns, "Probability", "Protein", "Mapped Proteins"]))
    for report in reports:
        for frame in pd.read_csv(report, sep="\t", usecols=usecols, dtype=str, keep_default_na=False, chunksize=10_000):
            for match in frame.to_dict("records"):
                if not passes_percolator_probability(match["Probability"]):
                    continue
                targets = target_proteins(match)
                if targets:
                    yield match, targets


def appended_only(targets: list[str]) -> bool:
    """Credit a target match to AlphaNovo when every target protein is appended.

    Parameters
    ----------
    targets : list of str
        Non-decoy proteins from :func:`target_proteins`; must not be empty.

    Returns
    -------
    bool
        Whether no reference protein explains the match.

    Example
    -------
    >>> from alphanovo.entrapment.accepted_psms import appended_only
    >>> appended_only(["a|alphanovo_1"]), appended_only(["a|alphanovo_1", "sp|P1|REF"])
    (True, False)
    """
    if not targets:
        raise ValueError("Source credit requires at least one target protein")
    return all(protein.startswith(APPENDED_PREFIX) for protein in targets)


def translate_modifications(assigned: pd.Series) -> pd.DataFrame:
    """Translate each distinct MSFragger modification string once into repository names and sites.

    Parameters
    ----------
    assigned : pandas.Series
        FragPipe ``Assigned Modifications`` strings.

    Returns
    -------
    pandas.DataFrame
        One row per distinct string with ``Assigned Modifications``, ``mods`` and ``mod_sites``,
        the modifications ordered by site.

    Raises
    ------
    ValueError
        If a string places several modifications on one residue.
    """
    translator = MSFraggerModificationTranslator(
        mass_mapped_mods=list(MODIFICATION_NAMES), mod_mass_tol=0.0001, rev_mod_mapping={}
    )
    modifications = translator.translate(pd.DataFrame({"_tmp_mods": assigned.unique()}))
    ordered = []
    for assignment, mods, mod_sites in modifications[["_tmp_mods", "mods", "mod_sites"]].itertuples(index=False):
        pairs = sorted(zip(map(int, mod_sites.split(";")), mods.split(";"), strict=True)) if mod_sites else []
        if len({site for site, _ in pairs}) != len(pairs):
            raise ValueError(f"Several modifications on one residue are not supported: {assignment}")
        names = ";".join(mod for _, mod in pairs)
        ordered.append((names, ";".join(str(site) for site, _ in pairs)))
    modifications[["mods", "mod_sites"]] = pd.DataFrame(
        ordered, index=modifications.index, columns=["mods", "mod_sites"]
    )
    return modifications.rename(columns={"_tmp_mods": "Assigned Modifications"})


class Source(StrEnum):
    """Credit of a target match in a search whose appended entries include shuffled controls."""

    REFERENCE = "reference"
    APPENDED = "appended"
    CONTROL = "control"
    SHARED = "shared"


def target_source(targets: list[str]) -> Source:
    """Credit a target match to the reference, an AlphaNovo candidate, a control or both appended sides.

    Any reference protein credits the reference. Among matches explained only by appended
    entries, controls are the ``CONTROL_PREFIX`` entries and candidates the others; a match
    to both is shared and counts for neither side.

    Parameters
    ----------
    targets : list of str
        Non-decoy proteins from :func:`target_proteins`; must not be empty.

    Returns
    -------
    Source
        Credit of the match.

    Example
    -------
    >>> from alphanovo.entrapment.accepted_psms import target_source
    >>> [str(target_source(t)) for t in (["sp|P1|REF", "a|entrap_1"], ["a|entrap_1"], ["a|alphanovo_1", "a|entrap_1"])]
    ['reference', 'control', 'shared']
    """
    if not appended_only(targets):
        return Source.REFERENCE
    controls = [protein.startswith(CONTROL_PREFIX) for protein in targets]
    if all(controls):
        return Source.CONTROL
    return Source.SHARED if any(controls) else Source.APPENDED
