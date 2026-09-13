"""Match peptides to the GENCODE phase-1 Ribo-seq ORFs and summarise recovery by evidence tier.

The catalogue is the 7,264-ORF release that Deutsch et al. (Nature 2026) searched against two
PeptideAtlas builds; its FASTA headers carry their per-ORF evidence label (``peptide_support``).
A peptide recovers an ORF when its I/L-normalised sequence is a substring of the ORF exactly or
after at most ``MAX_SUBSTITUTIONS`` mass-equivalent substitutions, and neither the peptide nor a
variant at that depth is a substring of a canonical protein or contaminant.
"""

import bisect
import re
from collections.abc import Iterator
from pathlib import Path

import pandas as pd

from alphanovo.utils.mass_equivalent import build_swap_table, generate_variants
from experiments.dark_immunopeptidome import mpnst_dia
from experiments.dark_immunopeptidome.data import INPUTS_DIR

ORF_FASTA = INPUTS_DIR / "gencode_Ribo-seq_ORFs.all.faa"
MAX_SUBSTITUTIONS = 2
TIER_ORDER = ("hla_tier1b", "hla_tier2b", "peptidein_hla", "peptidein_nonhla", "nonhla_only", "none")
TIER_LABELS = {
    "hla_tier1b": "HLA tier 1B",
    "hla_tier2b": "HLA tier 2B",
    "peptidein_hla": "peptidein, HLA",
    "peptidein_nonhla": "peptidein, non-HLA",
    "nonhla_only": "non-HLA only",
    "none": "no peptide evidence",
}
_CANONICAL = re.compile(r"^(sp|tr)\|[A-Z0-9-]+\||^NP_")


def read_fasta(path: Path) -> Iterator[tuple[str, str]]:
    """Yield ``(header, sequence)`` pairs."""
    header, chunks = None, []
    with path.open() as handle:
        for line in handle:
            if line.startswith(">"):
                if header is not None:
                    yield header, "".join(chunks)
                header, chunks = line[1:].strip(), []
            else:
                chunks.append(line.strip())
    if header is not None:
        yield header, "".join(chunks)


def orf_table(path: Path = ORF_FASTA) -> pd.DataFrame:
    """The catalogue with one row per ORF: ``orf``, ``gene``, ``biotype``, ``peptide_support``,
    ``annotation_decision`` and the I/L-normalised ``sequence``."""
    rows = []
    for header, seq in read_fasta(path):
        name, gene, *_ = header.split()[0].split(":")
        attrs = dict(item.split("=", 1) for item in header.split()[1:] if "=" in item)
        rows.append(
            {
                "orf": name,
                "gene": gene,
                "biotype": attrs["orf_biotype"],
                "peptide_support": attrs["peptide_support"],
                "annotation_decision": attrs.get("annotation_decision", ""),
                "sequence": mpnst_dia.normalize_il(seq.rstrip("*")),
            }
        )
    table = pd.DataFrame(rows)
    unknown = set(table["peptide_support"]) - set(TIER_ORDER)
    if unknown:
        raise ValueError(f"peptide_support labels outside the known tiers: {sorted(unknown)}")
    return table


class SubstringIndex:
    """Exact substring membership over many sequences: a k-mer prefilter, then verification."""

    def __init__(self, sequences: list[str], k: int = 8):
        self.k = k
        self.text = "\n".join(sequences)
        self.starts = []
        position = 0
        for seq in sequences:
            self.starts.append(position)
            position += len(seq) + 1
        self.kmers = {seq[i : i + k] for seq in sequences for i in range(len(seq) - k + 1)}

    def __contains__(self, peptide: str) -> bool:
        if len(peptide) < self.k:
            return peptide in self.text
        return peptide[: self.k] in self.kmers and peptide in self.text

    def containing(self, peptide: str) -> list[int]:
        """Indices of the sequences that contain ``peptide``."""
        found = set()
        i = self.text.find(peptide)
        while i != -1:
            found.add(bisect.bisect_right(self.starts, i) - 1)
            i = self.text.find(peptide, i + 1)
        return sorted(found)


def canonical_index(reference_fasta: Path = mpnst_dia.EXTENDED_FASTA_PATH) -> SubstringIndex:
    """Canonical proteins (sp|, tr|, NP_) and contaminants of the searched reference."""
    contaminants = mpnst_dia.contaminant_accessions()
    sequences = [
        mpnst_dia.normalize_il(seq)
        for header, seq in read_fasta(reference_fasta)
        if _CANONICAL.match(header.split()[0])
        or header.split()[0] in contaminants
        or "cRAP" in header.split()[0]
        or "Cont_" in header.split()[0]
    ]
    return SubstringIndex(sequences)


def match_peptides(
    peptides: set[str], orfs: pd.DataFrame, canonical: SubstringIndex, max_substitutions: int = MAX_SUBSTITUTIONS
) -> pd.DataFrame:
    """Peptide-ORF pairs recovered by the rule in the module docstring.

    Returns
    -------
    pandas.DataFrame
        Columns ``peptide``, ``orf_spelling`` (the substring found in the ORF), ``substitutions``
        and the ORF columns of ``orfs``.
    """
    swaps = build_swap_table()
    index = SubstringIndex(orfs["sequence"].tolist())
    rows = []
    for peptide in sorted(peptides):
        if peptide in canonical:
            continue
        spelling, depth = (peptide, 0) if peptide in index else (None, None)
        seen, frontier = {peptide}, {peptide}
        while spelling is None and (depth or 0) < max_substitutions:
            depth = (depth or 0) + 1
            frontier = set().union(*(generate_variants(v, swaps) for v in frontier)) - seen
            seen |= frontier
            in_orf = sorted(v for v in frontier if v in index)
            if in_orf:
                if any(v in canonical for v in frontier):
                    break
                spelling = in_orf[0]
        if spelling is None:
            continue
        rows.extend(
            {"peptide": peptide, "orf_spelling": spelling, "substitutions": depth, **orfs.iloc[j].to_dict()}
            for j in index.containing(spelling)
        )
    columns = ["peptide", "orf_spelling", "substitutions", *orfs.columns]
    return pd.DataFrame(rows, columns=columns)


def recovery_by_tier(hits: pd.DataFrame, orfs: pd.DataFrame) -> pd.DataFrame:
    """Per evidence tier: ORFs in the catalogue, ORFs recovered, peptides, and the recovered fraction."""
    table = pd.DataFrame(
        {
            "catalogue": orfs.groupby("peptide_support").size(),
            "orfs": hits.groupby("peptide_support")["orf"].nunique(),
            "peptides": hits.groupby("peptide_support")["peptide"].nunique(),
        }
    ).reindex(TIER_ORDER)
    table = table.fillna(0).astype(int)
    table["fraction"] = table["orfs"] / table["catalogue"]
    table.index.name = "tier"
    return table
