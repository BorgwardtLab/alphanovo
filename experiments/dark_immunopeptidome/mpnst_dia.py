"""Classify the MPNST DIA detections for Figure 6.

Canonical matches take priority. DIA-NN names the proteins of the spelling it scored, so
every sequence it did not place on a canonical or contaminant protein is also searched in
those proteins, after I/L collapse and within the allowed mass-equivalent substitutions; a
match makes it canonical, or excludes it when only a contaminant explains it. A
reference-only peptide counts as noncanonical when a de novo prediction accepted at the
predicted error level reaches it. Contaminant-only detections are excluded and source matches
are reported separately.
"""

import json
import re
from pathlib import Path

import pandas as pd

from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.io import read_fasta_records
from alphanovo.utils.mass_equivalent import (
    MassEquivalentSearchOptions,
    build_swap_table,
    find_mass_equivalent_matches,
    variant_map,
    variants_by_depth,
)
from alphanovo.utils.peptides import normalize_peptide_sequence

CANONICAL = "Canonical"
NONCANONICAL = "Noncanonical"
SOURCE_MATCH = "Source match"
NOVEL = "Novel"
OTHER_REFERENCE = "Other reference"
NCRNA = "ncRNA / pseudogene"
VARIANT = "SNV (WGS)"
MAPPED = "Genome/transcriptome-mapped"
CATEGORY_ORDER = (
    "5' uORF",
    "5' Overlap uORF",
    "Out-of-Frame",
    "3' dORF",
    "3' Overlap dORF",
    NCRNA,
    OTHER_REFERENCE,
    VARIANT,
    MAPPED,
    NOVEL,
)

_ORF_CATEGORIES = frozenset(CATEGORY_ORDER[:5])
# GENCODE phase-1 ORF biotypes, in the vocabulary of the panel categories.
PHASE1_CATEGORIES = {
    "uORF": "5' uORF",
    "uoORF": "5' Overlap uORF",
    "intORF": "Out-of-Frame",
    "dORF": "3' dORF",
    "doORF": "3' Overlap dORF",
    "lncRNA": NCRNA,
    "processed_transcript": NCRNA,
}
_SMORF_TYPES = {
    "uORF": "5' uORF",
    "overlapping.uORF": "5' Overlap uORF",
    "dORF": "3' dORF",
    "lncRNA": NCRNA,
    "Pseudogene": NCRNA,
}
_KIND_PRIORITY = ("canonical", "contaminant", "alphanovo", "control", "other")
_UNIPROT = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+)?$")
_ALPHANOVO = re.compile(r"alphanovo_\w+")
_NUORFDB = re.compile(r"GN=\S*\s+(.*?)\|nuORFdb_human")


def contaminant_accessions(paths: list[Path]) -> set[str]:
    """Accessions of the contaminant databases as DIA-NN writes them.

    Returns
    -------
    set of str
        Bare accessions for ``sp|``/``tr|`` headers, the first header token otherwise.
    """
    return {_dia_identifier(header) for path in paths for header, _ in read_fasta_records(path)}


def _dia_identifier(header: str) -> str:
    """Protein identifier as DIA-NN writes it for a FASTA header."""
    token = header.split(maxsplit=1)[0]
    parts = token.split("|")
    return parts[1] if len(parts) > 2 and parts[0] in ("sp", "tr") else token


def identifier_kind(identifier: str, contaminants: set[str]) -> str:
    """Classify one ``Protein.Ids`` identifier."""
    if _ALPHANOVO.search(identifier):
        return "alphanovo"
    if "entrap_" in identifier:
        return "control"
    if identifier in contaminants or identifier.startswith(("cRAP", "Cont_")):
        return "contaminant"
    # DIA-NN writes sp|/tr| records as the bare accession; bare accessions carrying a
    # ``|TX=`` suffix are the reference's unprefixed UniProt records, which extend_fasta and
    # the plate package treat as non-canonical.
    if _UNIPROT.match(identifier) or identifier.startswith("NP_"):
        return "canonical"
    return "other"


def reference_category(header: str) -> str:
    """ORF category of a reference FASTA header.

    nuORFdb records keep their ORF position when it is one of the five panel positions;
    every other nuORFdb transcript category, such as lincRNA, TUCP or nonsense-mediated
    decay, counts as ncRNA / pseudogene.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.mpnst_dia import reference_category
    >>> reference_category("ORF_1 GN=X 5' uORF|nuORFdb_human")
    "5' uORF"
    >>> reference_category("ORF_2 GN=nan TUCP|nuORFdb_human")
    'ncRNA / pseudogene'
    """
    if "nuORFdb_human" in header:
        match = _NUORFDB.search(header)
        if match is None:
            raise ValueError(f"cannot parse nuORFdb category from {header!r}")
        category = match.group(1)
        return category if category in _ORF_CATEGORIES else NCRNA
    if "|smORF_v4|" in header:
        orf_type = header.split("|smORF_v4|", maxsplit=1)[1].split("|", maxsplit=1)[0]
        if orf_type not in _SMORF_TYPES:
            raise ValueError(f"smORF type {orf_type!r} has no panel category ({header!r})")
        return _SMORF_TYPES[orf_type]
    return OTHER_REFERENCE


def read_headers(path: Path) -> dict[str, str]:
    """Map the first token of every FASTA header to the full header."""
    return {header.split()[0]: header for header, _ in read_fasta_records(path)}


def accepted_peptides(path: Path) -> set[str]:
    """I/L-normalised sequences of the predictions accepted at the predicted error level."""
    frame = pd.read_csv(path, usecols=["peptide_prediction_detokenized_unmodified"])
    return set(frame["peptide_prediction_detokenized_unmodified"].map(normalize_peptide_sequence))


def earliest_matches(peptides: set[str], proteins: dict[str, str], max_substitutions: int) -> pd.DataFrame:
    """Earliest substitution depth at which each peptide occurs in a protein.

    Depth zero searches the I/L-normalised peptide; each further depth adds the
    directional mass-equivalent variants one substitution beyond the previous one.

    Parameters
    ----------
    peptides : set of str
        I/L-normalised peptides.
    proteins : dict of str to str
        Protein IDs mapped to sequences, normalised for I/L before matching.
    max_substitutions : int
        Deepest substitution count searched.

    Returns
    -------
    pd.DataFrame
        One row per matched peptide: ``peptide``, the lexicographically first matching
        ``spelling`` at the earliest depth, ``substitutions`` and every protein
        containing that spelling as a sorted tuple in ``proteins``.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.mpnst_dia import earliest_matches
    >>> earliest_matches({"PEPTGGE", "WWWWW"}, {"P1": "MPEPTNEK", "P2": "PEPTNE"}, 2).to_dict("records")
    [{'peptide': 'PEPTGGE', 'spelling': 'PEPTNE', 'substitutions': 1, 'proteins': ('P1', 'P2')}]
    """
    swap_table = build_swap_table()
    spellings = {peptide: {peptide} for peptide in sorted(peptides)}
    depths = {peptide: variants_by_depth(peptide, swap_table, max_substitutions) for peptide in spellings}
    rows = []
    for substitutions in range(max_substitutions + 1):
        if not spellings:
            break
        _, found, _ = peptide_search(set().union(*spellings.values()), proteins, normalize_peptide_sequence)
        deeper = {}
        for peptide, current in spellings.items():
            matching = sorted(current & found.keys())
            if matching:
                rows.append(
                    {
                        "peptide": peptide,
                        "spelling": matching[0],
                        "substitutions": substitutions,
                        "proteins": tuple(sorted(found[matching[0]])),
                    }
                )
            elif variants := next(depths[peptide], None):
                deeper[peptide] = variants
        spellings = deeper
    return pd.DataFrame(rows, columns=["peptide", "spelling", "substitutions", "proteins"])


def reference_explanations(
    peptides: set[str],
    fasta_path: Path,
    contaminants: set[str],
    max_substitutions: int,
    *,
    carbamidomethyl_amines: bool,
) -> dict[str, str]:
    """Kind of protein that explains each peptide, canonical before contaminant.

    Parameters
    ----------
    peptides : set of str
        I/L-normalised peptides.
    fasta_path : Path
        Searched FASTA, whose canonical and contaminant records are the explanations.
    contaminants : set of str
        Contaminant identifiers as DIA-NN writes them.
    max_substitutions : int
        Mass-equivalent substitutions allowed between a peptide and a protein.
    carbamidomethyl_amines : bool
        Whether the sample is alkylated, so that an added glycine may be carbamidomethyl; see
        :class:`alphanovo.utils.mass_equivalent.MassEquivalentSearchOptions`.

    Returns
    -------
    dict of str to str
        ``"canonical"`` or ``"contaminant"`` for every explained peptide.
    """
    proteins: dict[str, dict[str, str]] = {"canonical": {}, "contaminant": {}}
    for header, sequence in read_fasta_records(fasta_path):
        identifier = _dia_identifier(header)
        kind = identifier_kind(identifier, contaminants)
        if kind in proteins:
            proteins[kind][identifier] = sequence
    options = MassEquivalentSearchOptions(
        max_substitutions=max_substitutions, include_exact=True, carbamidomethyl_amines=carbamidomethyl_amines
    )
    kinds: dict[str, str] = {}
    for kind, reference in proteins.items():
        kinds |= dict.fromkeys(find_mass_equivalent_matches(peptides - kinds.keys(), reference, options=options), kind)
    return kinds


def _alphanovo_category(identifiers: list[str], sequence: str, manifest: dict, headers: dict[str, str]) -> str:
    """Category of the appended entry a row maps to; the entry spelling the row's sequence wins."""
    accessions = [_ALPHANOVO.search(identifier).group(0) for identifier in identifiers]
    entries = [manifest[accession] for accession in accessions]
    same = [entry for entry in entries if normalize_peptide_sequence(entry["sequence"]) == sequence]
    # DIA-NN can identify a subsequence of an appended entry.
    entry = (same or entries)[0]
    if entry["class"] == "novel":
        return NOVEL
    return reference_category(headers[entry["matched_protein"]])


def _other_category(identifiers: list[str], headers: dict[str, str]) -> str:
    """Category of a reference-only row: the first annotated ORF record, else other reference."""
    categories = [reference_category(headers[identifier]) for identifier in identifiers]
    return next((category for category in categories if category != OTHER_REFERENCE), OTHER_REFERENCE)


def read_report(path: Path, max_pep: float, min_length: int) -> pd.DataFrame:
    """Read DIA rows passing the PEP and length gates, with shared peptide normalization."""
    report = pd.read_parquet(path, columns=["Run", "Protein.Ids", "Stripped.Sequence", "PEP"])
    report = report.loc[report.PEP.le(max_pep) & report["Stripped.Sequence"].str.len().ge(min_length)].copy()
    report["well"] = report.Run.str.extract(r"HumanP1_\d_([A-H]\d+)")[0]
    report["peptide"] = report["Stripped.Sequence"].map(normalize_peptide_sequence)
    return report


def detection_matrix(  # noqa: PLR0913
    *,
    report_path: Path,
    manifest_path: Path,
    fasta_path: Path,
    accepted_predictions: Path,
    contaminant_fastas: list[Path],
    settings: dict,
) -> pd.DataFrame:
    """Build disjoint peptide populations from accepted DIA rows and directional prediction matches."""
    wells = tuple(well for pair in settings["cell_line_wells"].values() for well in pair)
    report = read_report(report_path, settings["max_pep"], settings["min_length"])
    unknown = set(report["well"]) - set(wells)
    if unknown:
        raise ValueError(f"runs outside the MPNST wells: {sorted(unknown)}")

    contaminants = contaminant_accessions(contaminant_fastas)
    report["identifiers"] = report["Protein.Ids"].str.split(";")
    kinds = report["identifiers"].map(lambda ids: {identifier_kind(i, contaminants) for i in ids})
    report["kind"] = [next(kind for kind in _KIND_PRIORITY if kind in k) for k in kinds]
    # Two I/L spellings of one peptide can sit on different library entries; a canonical
    # explanation for either spelling makes the peptide canonical.
    rank = report["kind"].map(_KIND_PRIORITY.index)
    peptide_kind = report.assign(rank=rank).groupby("peptide")["rank"].min().map(_KIND_PRIORITY.__getitem__)
    report["kind"] = report["peptide"].map(peptide_kind)

    predicted = accepted_peptides(accepted_predictions)
    carbamidomethyl_amines = settings["extension"]["carbamidomethyl_amines"]
    options = MassEquivalentSearchOptions(
        max_substitutions=settings["max_substitutions"],
        include_exact=True,
        carbamidomethyl_amines=carbamidomethyl_amines,
    )
    reached = report["peptide"].isin(set(variant_map(list(predicted), build_swap_table(), None, options)))
    candidates = report["kind"].eq("alphanovo") | (report["kind"].eq("other") & reached)
    explained = reference_explanations(
        set(report.loc[candidates, "peptide"]),
        fasta_path,
        contaminants,
        settings["max_substitutions"],
        carbamidomethyl_amines=carbamidomethyl_amines,
    )
    report["kind"] = report["peptide"].map(explained).fillna(report["kind"])
    report.loc[report["kind"].eq("other") & reached, "kind"] = "folded"

    manifest = json.loads(manifest_path.read_text())
    headers = read_headers(fasta_path)
    rows = []
    for kind, population in (("canonical", CANONICAL), ("alphanovo", NONCANONICAL), ("folded", NONCANONICAL)):
        subset = report[report["kind"] == kind]
        for peptide, group in subset.groupby("peptide", sort=False):
            identifiers = group.iloc[0]["identifiers"]
            if kind == "canonical":
                category = ""
            elif kind == "alphanovo":
                alphanovo_ids = [i for i in identifiers if _ALPHANOVO.search(i)]
                category = _alphanovo_category(alphanovo_ids, peptide, manifest, headers)
            else:
                category = _other_category(identifiers, headers)
            detected = set(group["well"])
            rows.append(
                {
                    "peptide": peptide,
                    "population": population,
                    "origin": kind,
                    "category": category,
                    **{w: w in detected for w in wells},
                }
            )
    return pd.DataFrame(rows)
