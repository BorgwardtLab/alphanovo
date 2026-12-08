"""Assign accepted plasma peptides that a recorded variant or an isoform of a reference protein explains.

The cascade runs this step right after the reference assignment, so the peptides it takes reach
neither the antibody sources nor the framework inference. Both groups lie outside every canonical
SwissProt and contaminant entry of the searched FASTA. A variant peptide has exactly one placement
in the canonical entries with one substituted residue, and UniProt's list of human variants
(humsavar) records that substitution with a dbSNP identifier as benign or likely benign. An isoform
peptide is assigned to the reference by the search, lies in an entry labelled as an isoform and is
not one residue away from a canonical entry. A peptide that the search assigns to the reference
counts only as a reference form that predictions put in the library, so predictions support every
peptide of both groups. Immunoglobulin, T-cell receptor and HLA genes are excluded, because their
sequence variation belongs to the antibody categories and to HLA typing.
"""

import re
from collections import defaultdict
from pathlib import Path

import pandas as pd

from alphanovo.constants.constants import AMINO_ACIDS
from alphanovo.utils.fasta_mapping import peptide_search
from alphanovo.utils.io import read_fasta_records, write_tsv_atomic
from alphanovo.utils.peptides import normalize_peptide_sequence
from experiments.entrapment.fdp_report import read_library_reference_forms
from experiments.plasma.protein_origins import CONTAMINANT_PREFIXES

ISOFORM_ACCESSION = re.compile(r"-\d+$")
ISOFORM_LABEL = "Isoform of "
GENE = re.compile(r" GN=(\S+)")
IMMUNE_GENE = re.compile(r"(?:IG[HKL][VDJCAEGM]|IGLL|TR[ABDG][VDJC]|HLA-)")
HUMSAVAR_CHANGE = re.compile(r"p\.([A-Z][a-z]{2})(\d+)([A-Z][a-z]{2})$")
BENIGN = "LB/B"
THREE_LETTER_RESIDUES = {
    "Ala": "A", "Arg": "R", "Asn": "N", "Asp": "D", "Cys": "C", "Gln": "Q", "Glu": "E", "Gly": "G",
    "His": "H", "Ile": "I", "Leu": "L", "Lys": "K", "Met": "M", "Phe": "F", "Pro": "P", "Ser": "S",
    "Thr": "T", "Trp": "W", "Tyr": "Y", "Val": "V",
}  # fmt: skip
COLUMNS = [
    "peptide",
    "relation",
    "gene",
    "accession",
    "position",
    "canonical_residue",
    "peptide_residue",
    "humsavar_id",
    "dbsnp",
]


def read_reference_entries(fasta_path: Path) -> pd.DataFrame:
    """SwissProt and TrEMBL entries of the searched FASTA with their gene and entry kind.

    Parameters
    ----------
    fasta_path : pathlib.Path
        Searched FASTA with UniProt headers. Entries of other databases are skipped.

    Returns
    -------
    pandas.DataFrame
        ``identifier``, ``accession``, ``gene``, ``kind`` and ``sequence``. The kind is
        ``contaminant``, ``canonical`` for a SwissProt entry without an isoform suffix,
        ``isoform`` for another entry labelled as an isoform, and ``other``.
    """
    rows = []
    for header, sequence in read_fasta_records(fasta_path):
        identifier = header.split(maxsplit=1)[0]
        database, _, rest = identifier.partition("|")
        if database not in ("sp", "tr"):
            continue
        accession = rest.split("|")[0]
        if accession.lower().startswith(CONTAMINANT_PREFIXES):
            kind = "contaminant"
        elif database == "sp" and not ISOFORM_ACCESSION.search(accession):
            kind = "canonical"
        elif ISOFORM_LABEL in header:
            kind = "isoform"
        else:
            kind = "other"
        gene = GENE.search(header)
        rows.append((identifier, accession, gene.group(1) if gene else "", kind, sequence))
    return pd.DataFrame(rows, columns=["identifier", "accession", "gene", "kind", "sequence"])


def read_humsavar(path: Path) -> pd.DataFrame:
    """Single-residue variants of UniProt's humsavar list.

    Parameters
    ----------
    path : pathlib.Path
        ``humsavar.txt`` of a UniProt release.

    Returns
    -------
    pandas.DataFrame
        ``accession``, 1-based ``position``, ``canonical_residue``, ``variant_residue`` with I
        and L as I, ``humsavar_id``, ``category`` and ``dbsnp``.
    """
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) < 6 or not fields[2].startswith("VAR_"):
            continue
        change = HUMSAVAR_CHANGE.match(fields[3])
        if change and change.group(1) in THREE_LETTER_RESIDUES and change.group(3) in THREE_LETTER_RESIDUES:
            rows.append(
                (
                    fields[1],
                    int(change.group(2)),
                    THREE_LETTER_RESIDUES[change.group(1)],
                    normalize_peptide_sequence(THREE_LETTER_RESIDUES[change.group(3)]),
                    fields[2],
                    fields[4],
                    fields[5],
                )
            )
    columns = ["accession", "position", "canonical_residue", "variant_residue", "humsavar_id", "category", "dbsnp"]
    return pd.DataFrame(rows, columns=columns)


def substitution_sites(peptides: list[str], proteins: dict[str, str]) -> pd.DataFrame:
    """Place each peptide in the proteins with exactly one substituted residue, I and L being equal.

    Parameters
    ----------
    peptides : list of str
        Peptides absent from the proteins as written.
    proteins : dict of str to str
        Protein sequences by accession.

    Returns
    -------
    pandas.DataFrame
        One row per placement with ``peptide``, ``accession``, the 1-based ``position`` of the
        differing residue, the protein's ``canonical_residue`` and the ``peptide_residue``.
    """
    residues = sorted(set(map(normalize_peptide_sequence, AMINO_ACIDS)))
    sources = defaultdict(set)
    for peptide in peptides:
        normalized = normalize_peptide_sequence(peptide)
        for index, own in enumerate(normalized):
            for residue in residues:
                if residue != own:
                    sources[normalized[:index] + residue + normalized[index + 1 :]].add((peptide, index))
    _, found, _ = peptide_search(list(sources), proteins, normalize_peptide_sequence)
    rows = []
    for substituted, accessions in found.items():
        for accession in accessions:
            sequence = normalize_peptide_sequence(proteins[accession])
            start = sequence.find(substituted)
            while start != -1:
                rows.extend(
                    (peptide, accession, start + index + 1, proteins[accession][start + index], peptide[index])
                    for peptide, index in sources[substituted]
                )
                start = sequence.find(substituted, start + 1)
    return pd.DataFrame(rows, columns=["peptide", "accession", "position", "canonical_residue", "peptide_residue"])


def explained_peptides(
    assigned_to_reference: set[str],
    residual: set[str],
    entries: pd.DataFrame,
    humsavar: pd.DataFrame,
    predicted: set[str],
) -> pd.DataFrame:
    """Name the accepted peptides that a recorded benign variant or a reference isoform explains.

    Parameters
    ----------
    assigned_to_reference : set of str
        Accepted peptides that the search assigns to the reference.
    residual : set of str
        The other accepted peptides.
    entries : pandas.DataFrame
        Reference entries from :func:`read_reference_entries`.
    humsavar : pandas.DataFrame
        Recorded variants from :func:`read_humsavar`.
    predicted : set of str
        I/L-normalized reference sequences that predictions put in the library.

    Returns
    -------
    pandas.DataFrame
        One row per explained peptide with its ``relation``, ``variant`` or ``isoform``, the
        ``gene``, and for a variant the canonical ``accession``, ``position``, residues and the
        humsavar and dbSNP identifiers.
    """
    entries = entries.set_index("identifier")
    peptides = sorted(assigned_to_reference | residual)
    _, containing, _ = peptide_search(peptides, entries.sequence.to_dict(), normalize_peptide_sequence)
    kinds = {peptide: set(entries.kind[list(identifiers)]) for peptide, identifiers in containing.items()}
    outside = [peptide for peptide in peptides if not kinds.get(peptide, set()) & {"canonical", "contaminant"}]

    canonical = entries.loc[entries.kind.eq("canonical")].set_index("accession")
    sites = substitution_sites(outside, canonical.sequence.to_dict())
    sites["gene"] = sites.accession.map(canonical.gene).astype(str)
    sites["variant_residue"] = sites.peptide_residue.map(normalize_peptide_sequence)
    benign = humsavar.loc[humsavar.category.eq(BENIGN) & humsavar.dbsnp.str.startswith("rs")]
    single_placement = sites.loc[~sites.duplicated("peptide", keep=False)]
    variants = single_placement.merge(benign, on=["accession", "position", "canonical_residue", "variant_residue"])
    variants = variants.loc[~variants.gene.str.match(IMMUNE_GENE)].sort_values(["peptide", "accession", "position"])
    variants = variants.drop_duplicates("peptide").assign(relation="variant")

    unpredicted = {peptide for peptide in assigned_to_reference if normalize_peptide_sequence(peptide) not in predicted}
    one_residue_from_canonical = set(sites.peptide)
    isoforms = []
    for peptide in outside:
        isoform_entries = [i for i in containing.get(peptide, ()) if entries.kind[i] == "isoform"]
        genes = sorted(set(entries.gene[isoform_entries]) - {""})
        if (
            isoform_entries
            and peptide in assigned_to_reference
            and peptide not in one_residue_from_canonical
            and not any(IMMUNE_GENE.match(gene) for gene in genes)
        ):
            isoforms.append({"peptide": peptide, "relation": "isoform", "gene": ";".join(genes)})
    table = pd.concat([variants, pd.DataFrame(isoforms, columns=["peptide", "relation", "gene"])], ignore_index=True)
    table = table.loc[~table.peptide.isin(unpredicted)]
    return table[COLUMNS].astype({"position": "Int64"}).sort_values(["relation", "gene", "peptide"])


def assign(directory: Path, assigned_to_reference: set[str], residual: set[str], config: dict) -> dict[str, str]:
    """Write the explained peptides with their variant sites and return their cascade assignment.

    Parameters
    ----------
    directory : pathlib.Path
        Stage directory that receives ``peptides.tsv``.
    assigned_to_reference : set of str
        Accepted peptides that the search assigns to the reference.
    residual : set of str
        The other accepted peptides.
    config : dict
        ``provenance`` settings with ``reference_fasta``, ``library_reference_forms`` and ``humsavar``.

    Returns
    -------
    dict of str to str
        ``variant_isoform`` for every explained peptide.
    """
    forms = read_library_reference_forms(Path(config["library_reference_forms"]))
    explained = explained_peptides(
        assigned_to_reference,
        residual,
        read_reference_entries(Path(config["reference_fasta"])),
        read_humsavar(Path(config["humsavar"])),
        set(forms.sequence.map(normalize_peptide_sequence)),
    )
    write_tsv_atomic(explained, directory / "peptides.tsv")
    return dict.fromkeys(explained.peptide, "variant_isoform")
