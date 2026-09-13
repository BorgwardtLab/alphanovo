"""Peptide detections of the re-searched MPNST DIA runs behind Figure 6 panels a-c.

The MPNST DDA wells were re-predicted with the current AlphaNovo checkpoint (unconstrained
beam 10, precursor window), appended to the reference by extend_fasta with the bag-aware
coverage scope, and the 23 MPNST DIA runs were searched against a library predicted from that
FASTA. This module turns the DIA-NN report into a peptide-by-well detection matrix with two
disjoint populations, canonical and noncanonical, and an ORF category for every
noncanonical peptide.

A DIA-NN row is a detection when it passes the posterior-error and length gate. Rows that
co-map to a canonical protein (a ``sp|``/``tr|`` UniProt record, written by DIA-NN as the bare
accession, or RefSeq NP_) or a contaminant are canonical; rows whose only identifiers are
appended AlphaNovo entries are noncanonical. Rows that map only to other reference records
(nuORFdb transcripts, protein-index, RefSeq XP_, Ensembl, smORF) are noncanonical when
AlphaNovo's top beam predicted the peptide at the production score gate up to mass
equivalence, and are dropped otherwise. Noncanonical peptides whose sequence the plate-wide
source screen attributed to a bacterial, bovine or engineering-construct protein are set
aside as source matches. A well's detections are the union over its replicate runs.
"""

import glob
import json
import re
from pathlib import Path

import pandas as pd

from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from experiments.dark_immunopeptidome.data import INPUTS_DIR

CONTAMINANT_DIR = INPUTS_DIR / "contaminants"
CONTAMINANT_FASTAS = ("crap_ccp.fasta", "haogroup_universal.fasta")

TRACK_DIR = Path("/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/mpnst_beam10_window_bags")
REPORT_PATH = TRACK_DIR / "search_mpnst_dia_files_diann/report.parquet"
MANIFEST_PATH = TRACK_DIR / "extended.extend_manifest.json"
EXTENDED_FASTA_PATH = TRACK_DIR / "extended.fasta"
PREDICTION_DIR = Path(
    "/fs/pool/pool-mann-projects/Lebedev/dark/HumanP1/DDA/raw/joint_bidir_eval/inf_unconstrained_window_beam10"
)
# Post-search source screen of the plate-wide library (bacterial, bovine and construct
# matches of the DIA-confirmed novel groups); matched here by I/L-normalised sequence.
SOURCE_MATCHES_PATH = Path(
    "/fs/pool/pool-mann-projects/Lebedev/dark/shared/beam10_window_bags_merged/source_matches.csv"
)

# Plate-1 wells of the four MPNST lines, untreated then IFN-gamma treated.
CELL_LINE_WELLS = {
    "ST88-14": ("C11", "C12"),
    "ST88-3": ("D1", "D2"),
    "NF90-8": ("C7", "C8"),
    "S462": ("C9", "C10"),
}
WELLS = tuple(well for pair in CELL_LINE_WELLS.values() for well in pair)

MAX_PEP = 0.01
MIN_LENGTH = 9
MIN_SCORE = 0.9
MAX_SUBSTITUTIONS = 2

CANONICAL = "Canonical"
NONCANONICAL = "Noncanonical"
SOURCE_MATCH = "Source match"
NOVEL = "Novel"
OTHER_REFERENCE = "Other reference"
NCRNA = "ncRNA / pseudogene"
VARIANT = "SNV (WGS)"
CATEGORY_ORDER = (
    "5' uORF",
    "5' Overlap uORF",
    "Out-of-Frame",
    "3' dORF",
    "3' Overlap dORF",
    NCRNA,
    OTHER_REFERENCE,
    VARIANT,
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
_NCRNA_FAMILY = frozenset(
    ("lincRNA", "ncRNA Processed Transcript", "ncRNA Retained Intron", "snRNA", "Antisense", "TEC", "Pseudogene")
)
_SMORF_TYPES = {
    "uORF": "5' uORF",
    "overlapping.uORF": "5' Overlap uORF",
    "dORF": "3' dORF",
    "lncRNA": NCRNA,
    "Pseudogene": NCRNA,
}
_KIND_PRIORITY = ("canonical", "contaminant", "alphanovo", "other")
_UNIPROT = re.compile(r"^([OPQ][0-9][A-Z0-9]{3}[0-9]|[A-NR-Z][0-9]([A-Z][A-Z0-9]{2}[0-9]){1,2})(-\d+)?$")
_ALPHANOVO = re.compile(r"alphanovo_\w+")
_NUORFDB = re.compile(r"GN=\S*\s+(.*?)\|nuORFdb_human")


def normalize_il(peptide: str) -> str:
    """Collapse leucine onto the mass-equivalent isoleucine."""
    return peptide.replace("L", "I")


def contaminant_accessions() -> set[str]:
    """Accessions of the contaminant databases as DIA-NN writes them.

    Returns
    -------
    set of str
        Bare accessions for ``sp|``/``tr|`` headers, the first header token otherwise.
    """
    accessions = set()
    for name in CONTAMINANT_FASTAS:
        for line in (CONTAMINANT_DIR / name).read_text().splitlines():
            if line.startswith(">"):
                token = line[1:].split()[0]
                parts = token.split("|")
                accessions.add(parts[1] if len(parts) > 2 and parts[0] in ("sp", "tr") else token)
    return accessions


def identifier_kind(identifier: str, contaminants: set[str]) -> str:
    """Classify one ``Protein.Ids`` identifier.

    Parameters
    ----------
    identifier : str
        One semicolon-separated element of ``Protein.Ids``.
    contaminants : set of str
        Output of :func:`contaminant_accessions`.

    Returns
    -------
    str
        ``"alphanovo"``, ``"contaminant"``, ``"canonical"`` or ``"other"``.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.mpnst_dia import identifier_kind
    >>> identifier_kind("a|alphanovo_nc_152|alphanovo_nc_152", set())
    'alphanovo'
    >>> identifier_kind("P07203-2", set())
    'canonical'
    >>> identifier_kind("ENST00000419783.1_2_3:49395567-49395990:-|GN=GPX1", set())
    'other'
    >>> identifier_kind("A9UF00|TX=9606", set())
    'other'
    """
    if _ALPHANOVO.search(identifier):
        return "alphanovo"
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

    Parameters
    ----------
    header : str
        Full header line without the leading ``>``.

    Returns
    -------
    str
        One of :data:`CATEGORY_ORDER` except ``Novel``.

    Raises
    ------
    ValueError
        If a nuORFdb or smORF annotation is outside the categories the panel defines.

    Example
    -------
    >>> from experiments.dark_immunopeptidome.mpnst_dia import reference_category
    >>> reference_category("ENST00000425263.5_1_2:44586762-44586792:-|GN=PREPL Out-of-Frame|nuORFdb_human")
    'Out-of-Frame'
    >>> reference_category("C10orf82_10:118429592-118427834:-|GN=C10orf82|smORF_v4|uORF|")
    "5' uORF"
    >>> reference_category("IP_4375342|TX=9606 OS=Human GN=LOC107987244 TA=XR_001752777.2 PA=IP_4375342")
    'Other reference'
    """
    if "nuORFdb_human" in header:
        match = _NUORFDB.search(header)
        if match is None:
            raise ValueError(f"cannot parse nuORFdb category from {header!r}")
        category = match.group(1)
        if category in _ORF_CATEGORIES:
            return category
        if category in _NCRNA_FAMILY:
            return NCRNA
        raise ValueError(f"nuORFdb category {category!r} has no panel category ({header!r})")
    if "|smORF_v4|" in header:
        orf_type = header.split("|smORF_v4|", maxsplit=1)[1].split("|", maxsplit=1)[0]
        if orf_type not in _SMORF_TYPES:
            raise ValueError(f"smORF type {orf_type!r} has no panel category ({header!r})")
        return _SMORF_TYPES[orf_type]
    return OTHER_REFERENCE


def read_headers(path: Path) -> dict[str, str]:
    """Map the first token of every FASTA header to the full header.

    Parameters
    ----------
    path : pathlib.Path
        FASTA file.

    Returns
    -------
    dict of str to str
    """
    headers = {}
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                header = line[1:].rstrip("\n")
                headers[header.split()[0]] = header
    return headers


def confident_predictions(prediction_dir: Path, wells: tuple[str, ...], min_score: float) -> set[str]:
    """I/L-normalised top-beam predictions at or above the score gate.

    Parameters
    ----------
    prediction_dir : pathlib.Path
        Directory of per-well ``*_<well>_predictions.csv`` files.
    wells : tuple of str
        Wells to read.
    min_score : float
        Lowest score kept.

    Returns
    -------
    set of str

    Raises
    ------
    FileNotFoundError
        If a well has no prediction file.
    """
    peptides: set[str] = set()
    for well in wells:
        matches = glob.glob(f"{prediction_dir}/*_{well}_predictions.csv")
        if len(matches) != 1:
            raise FileNotFoundError(
                f"expected one prediction file for well {well} under {prediction_dir}, found {matches}"
            )
        frame = pd.read_csv(
            matches[0], usecols=["peptide_prediction_detokenized_unmodified", "score", "beam_rank"], low_memory=False
        ).dropna()
        kept = frame.loc[
            (frame["beam_rank"] == 0) & (frame["score"] >= min_score), "peptide_prediction_detokenized_unmodified"
        ]
        peptides.update(normalize_il(str(peptide).strip().upper()) for peptide in kept)
    peptides.discard("")
    return peptides


def predicted_up_to_mass_equivalence(peptides: set[str], predicted: set[str], max_substitutions: int) -> set[str]:
    """Peptides that the prediction set reaches exactly or by mass-equivalent substitution.

    Parameters
    ----------
    peptides : set of str
        I/L-normalised peptides to test.
    predicted : set of str
        I/L-normalised predictions.
    max_substitutions : int
        Deepest substitution round tried.

    Returns
    -------
    set of str
        The subset of ``peptides`` reached.
    """
    swaps = build_swap_table()
    reached = {peptide for peptide in peptides if peptide in predicted}
    for peptide in peptides - reached:
        # Each round substitutes once more on the previous round's variants, so a peptide
        # two confusions away from a prediction is still reached.
        frontier = {peptide}
        for _ in range(max_substitutions):
            frontier = set().union(*(generate_variants(variant, swaps) for variant in frontier))
            if frontier & predicted:
                reached.add(peptide)
                break
    return reached


def _alphanovo_category(identifiers: list[str], sequence: str, manifest: dict, headers: dict[str, str]) -> str:
    """Category of the appended entry a row maps to; the entry spelling the row's sequence wins."""
    accessions = [_ALPHANOVO.search(identifier).group(0) for identifier in identifiers]
    entries = [manifest[accession] for accession in accessions]
    same = [entry for entry in entries if normalize_il(entry["sequence"]) == sequence]
    entry = (same or entries)[0]
    if entry["class"] == "novel":
        return NOVEL
    return reference_category(headers[entry["matched_protein"]])


def _other_category(identifiers: list[str], headers: dict[str, str]) -> str:
    """Category of a reference-only row: the first annotated ORF record, else other reference."""
    categories = [reference_category(headers[identifier]) for identifier in identifiers]
    return next((category for category in categories if category != OTHER_REFERENCE), OTHER_REFERENCE)


def detection_matrix(
    report_path: Path = REPORT_PATH,
    manifest_path: Path = MANIFEST_PATH,
    fasta_path: Path = EXTENDED_FASTA_PATH,
    prediction_dir: Path = PREDICTION_DIR,
    source_matches_path: Path = SOURCE_MATCHES_PATH,
) -> pd.DataFrame:
    """Peptide-by-well detection matrix with disjoint canonical and noncanonical populations.

    Parameters
    ----------
    report_path : pathlib.Path
        DIA-NN report of the MPNST search.
    manifest_path : pathlib.Path
        extend_fasta manifest of the appended entries.
    fasta_path : pathlib.Path
        Searched FASTA, for the reference annotations.
    prediction_dir : pathlib.Path
        AlphaNovo predictions of the MPNST DDA wells.
    source_matches_path : pathlib.Path
        Plate-wide source-screen table; a noncanonical peptide with a listed sequence becomes
        a ``Source match`` and leaves both populations.

    Returns
    -------
    pandas.DataFrame
        One row per I/L-normalised peptide: ``peptide``, ``population`` (``Canonical``,
        ``Noncanonical`` or ``Source match``), ``origin`` (``canonical``, ``alphanovo`` for an appended entry or
        ``folded`` for a reference-only peptide AlphaNovo predicted), ``category`` (blank for
        canonical) and one boolean column per well in :data:`WELLS`.
    """
    report = pd.read_parquet(report_path, columns=["Run", "Protein.Ids", "Stripped.Sequence", "PEP"])
    report = report[(report["PEP"] < MAX_PEP) & (report["Stripped.Sequence"].str.len() >= MIN_LENGTH)].copy()
    report["well"] = report["Run"].str.extract(r"HumanP1_\d_([A-H]\d+)")[0]
    unknown = set(report["well"]) - set(WELLS)
    if unknown or report["well"].isna().any():
        raise ValueError(f"runs outside the MPNST wells: {sorted(unknown)}")
    report["peptide"] = report["Stripped.Sequence"].map(normalize_il)

    contaminants = contaminant_accessions()
    report["identifiers"] = report["Protein.Ids"].str.split(";")
    kinds = report["identifiers"].map(lambda ids: {identifier_kind(i, contaminants) for i in ids})
    report["kind"] = [next(kind for kind in _KIND_PRIORITY if kind in k) for k in kinds]
    # Two I/L spellings of one peptide can sit on different library entries; a canonical
    # explanation for either spelling makes the peptide canonical.
    rank = report["kind"].map(_KIND_PRIORITY.index)
    peptide_kind = report.assign(rank=rank).groupby("peptide")["rank"].min().map(_KIND_PRIORITY.__getitem__)
    report["kind"] = report["peptide"].map(peptide_kind)

    other = set(report.loc[report["kind"] == "other", "peptide"])
    predicted = confident_predictions(prediction_dir, WELLS, MIN_SCORE)
    folded = predicted_up_to_mass_equivalence(other, predicted, MAX_SUBSTITUTIONS)
    report.loc[report["peptide"].isin(folded), "kind"] = "folded"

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
                    **{w: w in detected for w in WELLS},
                }
            )
    matrix = pd.DataFrame(rows)
    sources = pd.read_csv(source_matches_path)
    listed = matrix["peptide"].isin(set(sources["sequence"].map(normalize_il)))
    matrix.loc[listed & matrix["population"].eq(NONCANONICAL), "population"] = SOURCE_MATCH
    return matrix
